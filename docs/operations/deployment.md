# Deployment and release

OpenRoots runs as three environments: **dev**, **staging** and **prod**. Each is a
separate Docker Compose project built from the same
[`deploy/docker-compose.deploy.yml`](../../deploy/docker-compose.deploy.yml): the five
services of the local stack (TimescaleDB, Mosquitto, Spring backend, Go ingestion,
nginx frontend), with the three application services pulled from GHCR instead of
built from source.

## How a change reaches production

| Trigger | Target | Approval | Extra gates |
|---|---|---|---|
| push to `main` | dev | none | CI, images exist |
| tag `vX.Y.Z-rc.N` | staging | 1 reviewer | CI, images exist, commit on `main`, pre-deploy backup |
| tag `vX.Y.Z` | prod | 1 reviewer + 10 min wait | all of the above, CHANGELOG entry, same commit deployed to staging successfully |

[`release.yml`](../../.github/workflows/release.yml) runs these jobs in order:

1. **plan**: `validate_release.py classify` maps the ref to an environment. Any other ref fails.
2. **test**: the whole of [`ci.yml`](../../.github/workflows/ci.yml), reused through `workflow_call`.
3. **build and push images**: backend, ingestion and frontend go to
   `ghcr.io/<owner>/openroots-<service>` with two tags, `sha-<7>` and the version.
   Each image gets build provenance attached.
4. **validate release**: `validate_release.py check` runs the release gates and writes them to the job summary.
5. **deploy dev / staging / prod**: only the job for the target environment runs. It runs on
   the self-hosted runner under its GitHub Environment, so approvals and environment
   secrets apply there. It runs these steps:
   1. check the deploy token
   2. back up the environment (staging and prod only)
   3. run the [`deploy-stack`](../../.github/actions/deploy-stack/action.yml) action
   4. run the health check

The same image digest moves from dev to staging to prod. Prod never rebuilds: its
images are the ones that already passed staging.

### Cutting a release

```bash
git tag v1.2.0-rc.1 && git push origin v1.2.0-rc.1   # → staging, after approval
# test staging; add "## [1.2.0] - YYYY-MM-DD" to CHANGELOG.md on main
git tag v1.2.0 <same commit as the rc> && git push origin v1.2.0   # → prod, after approval
```

A prod tag on a commit that never reached staging fails the
`deployed to staging successfully` gate.

## Where the stacks run

All three environments run on the self-hosted Windows runner
(`[self-hosted, Windows, X64, openroots-smoke]`). Each environment has its own
directory under `C:\openroots\<env>\`, outside the runner workspace, holding:

- `docker-compose.yml` and `mosquitto/config/`, copied from the repo at deploy time
- `.env`: the non-secret [`deploy/environments/<env>.env`](../../deploy/environments/) plus that environment's secrets
- `release.json`: the image tag, commit and run that are currently deployed. Rollback uses this file.

Each environment's port block keeps it clear of the local dev stack:

| Env | Frontend | Backend | Ingestion | Postgres | MQTT |
|---|---|---|---|---|---|
| dev | 15173 | 18080 | 18081 | 15432 | 11883 |
| staging | 25173 | 28080 | 28081 | 25432 | 21883 |
| prod | 35173 | 38080 | 38081 | 35432 | 31883 |

Container names are not fixed. Compose prefixes everything with the project name
(`openroots-prod-backend-1`), which is what lets three stacks share one Docker engine.

## Health check and rollback

[`healthcheck.py`](../../deploy/scripts/healthcheck.py) waits up to 4 minutes for two things:

- Every container is running, and every container with a healthcheck (database, broker) reports healthy.
- `/actuator/health` returns `UP`, ingestion `/health` returns 200, and the frontend serves its index.

If the new release fails, `deploy-stack` sets `IMAGE_TAG` back to the tag in
`release.json`, starts the previous release, checks its health and **still fails the
job**, so the deployment is shown as failed on GitHub.

## One-time GitHub setup

Create three environments under **Settings → Environments**:

| Environment | Required reviewers | Wait timer | Deployment branches and tags |
|---|---|---|---|
| `dev` | — | — | `main` |
| `staging` | 1 | — | tags `v*.*.*-rc.*` |
| `prod` | 1 | 10 min | tags `v*.*.*` |

Environment secrets are set separately in each environment:

- `POSTGRES_PASSWORD`
- `OPENROOTS_JWT_SECRET`
- `MQTT_ADMIN_PASSWORD`
- `MQTT_INGESTOR_PASSWORD`
- `INGESTION_REGISTRY_API_KEY`
- optional: `OPENROOTS_BOOTSTRAP_ADMIN_EMAIL` and `OPENROOTS_BOOTSTRAP_ADMIN_PASSWORD`

Repository secrets and variables:

| Name | Kind | Purpose |
|---|---|---|
| `GHCR_DEPLOY_TOKEN` | secret | Image pull token for the runner; see [credentials](credentials.md) |
| `GHCR_DEPLOY_USER` | variable | Account that owns that token |
| `SUPABASE_SERVICE_KEY` | secret | Backup catalog writes; see [backups](backups.md) |
| `SUPABASE_URL`, `BACKUP_BUCKET`, `AWS_REGION`, `AWS_BACKUP_ROLE_ARN` | variables | Backup targets |
| `SMOKE_PYTHON` | variable | Optional path to `python.exe` on the runner |

Because the repository is public, none of the self-hosted workflows may ever be triggered
by `pull_request`.
