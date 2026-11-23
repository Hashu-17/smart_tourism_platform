-- Catalog of backups and release artifacts stored in S3. Written by infra/backup.

create type backup_status as enum ('running', 'uploaded', 'validated', 'failed', 'skipped');

create table backup_runs (
    id            uuid primary key default gen_random_uuid(),
    environment   text not null check (environment in ('dev', 'staging', 'prod')),
    reason        text not null check (reason in ('scheduled', 'pre-deploy', 'manual')),
    git_sha       text,
    gh_run_id     bigint,
    gh_run_url    text,
    status        backup_status not null default 'running',
    started_at    timestamptz not null default now(),
    finished_at   timestamptz,
    error         text
);

create table artifacts (
    id            uuid primary key default gen_random_uuid(),
    run_id        uuid not null references backup_runs (id) on delete cascade,
    service       text not null,
    kind          text not null check (kind in ('pg_dump', 'tar_gz', 'image_manifest', 'image_archive', 'config')),
    s3_bucket     text not null,
    s3_key        text not null,
    sha256        char(64) not null,
    size_bytes    bigint not null check (size_bytes >= 0),
    status        backup_status not null default 'uploaded',
    created_at    timestamptz not null default now(),
    validated_at  timestamptz,
    error         text,
    unique (s3_bucket, s3_key)
);

create index artifacts_run_idx on artifacts (run_id);
create index artifacts_latest_idx on artifacts (service, status, created_at desc);
create index backup_runs_env_idx on backup_runs (environment, started_at desc);

-- Newest validated artifact per environment and service; used by the freshness check.
create view latest_validated_artifacts as
select distinct on (r.environment, a.service)
       r.environment, a.service, a.kind, a.s3_key, a.sha256, a.validated_at, a.run_id
from artifacts a
join backup_runs r on r.id = a.run_id
where a.status = 'validated'
order by r.environment, a.service, a.validated_at desc;

-- No policies: anon and authenticated keys get nothing; only the service role writes.
alter table backup_runs enable row level security;
alter table artifacts enable row level security;
