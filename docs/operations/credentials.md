# Deployment credentials

## Inventory

| Credential | Where | Lifetime | Scope |
|---|---|---|---|
| `GHCR_DEPLOY_TOKEN` | repository secret | **7 days**, enforced | `read:packages` only |
| AWS backup role | OIDC, nothing stored | 1 hour per job | S3 put/get on the backup bucket |
| `GITHUB_TOKEN` | issued per run | the job | `packages: write` only in the image job |
| App secrets (DB, JWT, MQTT, registry key) | environment secrets, one set per env | rotated by hand | one environment each |
| `SUPABASE_SERVICE_KEY` | repository secret | until revoked | backup catalog |

## The 7-day deploy token

The runner pulls application images with a classic personal access token. GHCR does
not accept fine-grained tokens. The token has only the `read:packages` scope and is
created with a **7-day expiration**. If it leaks, it can only pull images, and only for a week.

[`check_token_expiry.py`](../../deploy/scripts/check_token_expiry.py) reads the
`github-authentication-token-expiration` and `x-oauth-scopes` headers that GitHub
returns for the token. It **fails** in these cases:

- the token has no expiry, or expires more than 7 days from now
- the token has already expired, or GitHub rejects it
- the token has any scope besides `read:packages`

It **warns** when less than 48 hours remain.

The check runs at two points:

- **Before every deploy**, as the first step of each deploy job. A token that breaks the policy stops the deploy.
- **Daily**, in [`credentials-check.yml`](../../.github/workflows/credentials-check.yml).
  When the status is not `ok`, it opens a `credential-rotation` issue, or comments on the open one.

The token value is never printed. Only its expiry date and status reach the logs and the job summary.

### Rotating it (weekly)

1. GitHub → Settings → Developer settings → Personal access tokens (classic) → Generate new token.
2. Expiration **7 days**; scope **`read:packages`** only.
3. Repository → Settings → Secrets and variables → Actions → update `GHCR_DEPLOY_TOKEN`.
4. Run **Actions → Credentials check** and confirm it reports `ok` with the new expiry.
5. Delete the old token and close the `credential-rotation` issue.

## App secrets

Generate new values the same way as in `.env.example`, for example
`openssl rand -base64 48` for the JWT key. Update the environment secret, then redeploy
that environment:

- dev: re-run the latest `main` release.
- staging or prod: re-run the tag's release.

Changing `POSTGRES_PASSWORD` for an existing database also needs an
`ALTER ROLE ... PASSWORD` inside the database first. The variable is only read when
the volume is created.
