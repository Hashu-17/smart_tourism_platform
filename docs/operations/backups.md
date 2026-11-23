# Backups and artifact catalog

Every staging and prod stack is backed up **nightly at 02:00 IST** and **before every
deploy**. Artifacts go to S3. Each run and each artifact is recorded in a Supabase
catalog, and nothing counts as backed up until it has been read back from S3 and
checked.

## What is backed up

| Source | Artifact | Kind | How it is checked |
|---|---|---|---|
| database | `database.dump` (`pg_dump -Fc`) | `pg_dump` | `PGDMP` header, then `pg_restore --list` in the database container |
| mosquitto | `mosquitto-data.tar.gz` (dynamic-security users, ACLs, persistence) | `tar_gz` | archive opens and is not empty |
| backend, ingestion, frontend | `<service>-image.json`: image, ID and registry digest. A full `docker save` archive with `save_images`. | `image_manifest` / `image_archive` | has a `sha256:` registry digest / archive contains `manifest.json` |
| config | `stack-config.tar.gz`: compose file, `release.json`, `.env` with secrets redacted | `config` | contains `docker-compose.yml` and `.env.redacted` |

The image manifests are enough to restore, because GHCR keeps every `sha-` tag. Use
`save_images` before deleting old packages, or to keep a copy outside GitHub.

## Flow

```
backup.py
  create backup_runs row (running)
  stack not running? → run = skipped, exit 0     (first deploy of an environment)
  for each source: collect → sha256 → upload to S3 → artifacts row (uploaded)
  download every object again → checksum must match catalog → kind-specific check
  artifacts → validated | failed;  run → validated | failed
```

S3 layout: `s3://<bucket>/<env>/<service>/<yyyy>/<mm>/<dd>/<run_id>/<file>`

A scheduled run also calls `validate.py --freshness-hours 26`. This re-reads the latest
run and flags any service that has had no validated artifact in the last 26 hours.

## Failed runs are flagged in three places

1. The workflow fails. `::error::` annotations and the job summary table name the broken artifact.
2. The catalog shows `status = 'failed'` with an `error` on the run and the artifact.
3. [`backup.yml`](../../.github/workflows/backup.yml) opens a GitHub issue labelled
   `backup-failure`, or adds a comment if one is already open. A failed pre-deploy
   backup also blocks that deploy.

Useful catalog queries:

```sql
-- runs that need attention
select environment, reason, started_at, error, gh_run_url
from backup_runs where status = 'failed' order by started_at desc;

-- newest good artifact per service
select * from latest_validated_artifacts where environment = 'prod';
```

## Restore

```powershell
aws s3 cp s3://<bucket>/prod/database/<date>/<run_id>/database.dump .
docker compose -p openroots-prod exec -T database `
  pg_restore -U openroots_prod -d openroots_prod --clean --if-exists < database.dump
```

To restore the broker, stop `mosquitto`, extract `mosquitto-data.tar.gz` into its
`mosquitto_data` volume, and start it again. To restore a release, set `IMAGE_TAG`
in `C:\openroots\<env>\.env` to the tag in the image manifest, then run
`docker compose up -d`.

## One-time setup

**AWS** (policies live in [`infra/aws/`](../../infra/aws/); replace `<ACCOUNT_ID>` and `<BACKUP_BUCKET>`):

```bash
aws s3api create-bucket --bucket <BACKUP_BUCKET> --region <region> \
  --create-bucket-configuration LocationConstraint=<region>
aws s3api put-public-access-block --bucket <BACKUP_BUCKET> \
  --public-access-block-configuration BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
aws s3api put-bucket-versioning --bucket <BACKUP_BUCKET> --versioning-configuration Status=Enabled
aws s3api put-bucket-encryption --bucket <BACKUP_BUCKET> --server-side-encryption-configuration file://infra/aws/bucket-encryption.json
aws s3api put-bucket-lifecycle-configuration --bucket <BACKUP_BUCKET> --lifecycle-configuration file://infra/aws/bucket-lifecycle.json

aws iam create-open-id-connect-provider --url https://token.actions.githubusercontent.com --client-id-list sts.amazonaws.com
aws iam create-role --role-name openroots-backup --assume-role-policy-document file://infra/aws/iam-trust-policy-oidc.json
aws iam put-role-policy --role-name openroots-backup --policy-name s3-backups --policy-document file://infra/aws/iam-role-policy.json
```

GitHub Actions assumes the role through OIDC, so no AWS access keys are stored anywhere.
The trust policy accepts only `main` and the `staging` and `prod` environments. The role
can write and read objects but not delete them; versioning and lifecycle rules handle
retention (Glacier Instant Retrieval after 30 days, deletion after 180).

**Supabase:** run
[`infra/supabase/migrations/0001_artifact_catalog.sql`](../../infra/supabase/migrations/0001_artifact_catalog.sql)
in the SQL editor. Then set the `SUPABASE_URL` variable and the `SUPABASE_SERVICE_KEY`
secret. RLS is on with no policies, so the public anon key can neither read nor write the catalog.
