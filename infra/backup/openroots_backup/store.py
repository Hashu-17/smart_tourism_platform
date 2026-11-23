"""S3 storage for backup artifacts. Credentials come from GitHub OIDC via the environment."""

from __future__ import annotations

from pathlib import Path


class S3Store:
    def __init__(self, bucket: str, region: str | None = None):
        import boto3  # imported here so the rest of the package works without it

        self.bucket = bucket
        self.client = boto3.client("s3", region_name=region)

    def upload(self, path: Path, key: str, sha256: str) -> None:
        self.client.upload_file(
            str(path), self.bucket, key,
            ExtraArgs={"Metadata": {"sha256": sha256}, "ServerSideEncryption": "AES256"},
        )

    def download(self, key: str, target: Path) -> None:
        self.client.download_file(self.bucket, key, str(target))
