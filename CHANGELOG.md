# Changelog

Production releases (`vX.Y.Z`) must have an entry here; `validate_release.py` checks it.

## [Unreleased]

### Added
- Release pipeline: images on GHCR, deployments to dev, staging and prod with approvals.
- Computer vision in `vision/`: people counting with YOLOv8, SORT/ByteTrack and OSNet re-identification, and
  number plate reading with EasyOCR, benchmarked on MOT17.
