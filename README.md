# OpenRoots

[![CI](https://github.com/Hashu-17/openroots/actions/workflows/ci.yml/badge.svg)](https://github.com/Hashu-17/openroots/actions/workflows/ci.yml)
[![Release](https://github.com/Hashu-17/openroots/actions/workflows/release.yml/badge.svg)](https://github.com/Hashu-17/openroots/actions/workflows/release.yml)
[![Backup](https://github.com/Hashu-17/openroots/actions/workflows/backup.yml/badge.svg)](https://github.com/Hashu-17/openroots/actions/workflows/backup.yml)

Our platform can currently manage projects, registered devices, and telemetry ingestion and display. 

## Features
- Create and manage  projects.
- Register physical devices under a project.
- Configure multiple sensor channels for each device.
- View projects, devices, sensors, and telemetry from the web interface.

## System Requirements
- Java 21 or newer.
- Go (version in `ingestion/go.mod`) for ingestion-service development.
- Maven 3.9 or newer.
- Node.js and npm for frontend development.
- Docker Engine or Docker Desktop.
- Docker Compose v2.
- PostgreSQL/TimescaleDB for application data.
- Eclipse Mosquitto for MQTT communication.
- Ports `5173`, `8080`, `8081`, `5432`, and `1883` available locally.

## Deploying Locally
1. Clone the repository and open a terminal in the project root.
2. Copy `.env.example` to `.env`.
3. Replace the placeholder database, JWT, MQTT and ingestion registry secrets in `.env`.
4. Start the complete local stack:

   ```bash
   docker compose up --build
   ```

5. Open the frontend at `http://localhost:5173`.
6. The backend is available at `http://localhost:8080`.
7. Check backend health at `http://localhost:8080/actuator/health`.
8. Stop the services with:

   ```bash
   docker compose down
   ```

The Compose stack starts the database, MQTT broker, Spring Boot backend, Go ingestion service, and frontend. On this branch MQTT telemetry is consumed by the Go service in [`ingestion/`](ingestion/README.md); everything else matches `spring-mqtt-ingestion`. Database and broker data are stored in Docker volumes. To remove those volumes and reset local data, run `docker compose down -v`.

## Computer Vision

[`vision/`](vision/README.md) counts people crossing a line or entering a zone at a site, and reads vehicle
number plates. YOLOv8 detects people and vehicles, SORT or ByteTrack follows them between frames, and OSNet
re-identification links people back after they are hidden. EasyOCR reads the plates. It runs on a camera
feed or a video file, including a Raspberry Pi camera, and is measured on the MOT17 benchmark.

```bash
cd vision
pip install -r requirements.txt
python -m footfall.count --source people.mp4 --tracker bytetrack --reid --show
```

## Documentation

- The in depth documentation - [Complete Documentation](docs/README.md)
- [Testing and CI](docs/testing/README.md) — where unit, integration and end-to-end tests live, and what runs on a pull request.
- [MQTT smoke and fleet load tests](docs/testing/mqtt-smoke-and-load.md) — run a GitHub Actions end-to-end smoke test or simulate a fleet publishing telemetry.

## Operations

- [Deployment and release](docs/operations/deployment.md): dev, staging and prod environments, approvals, release gates and rollback.
- [Backups and artifact catalog](docs/operations/backups.md): nightly and pre-deploy backups to S3, the Supabase catalog, validation and restore.
- [Deployment credentials](docs/operations/credentials.md): the 7-day deploy token policy and how to rotate secrets.
