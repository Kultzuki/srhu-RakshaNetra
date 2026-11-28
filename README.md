# Himovation 26 · RakshaNetra

Local video surveillance prototype: YOLO pose tracking, pairwise ST-GCN++ fight inference, graph aggregation, and configurable fall, bag, and auxiliary threat detection.

## Team Codesight

**Team lead:** Prashant Krishan Bharti

**Team members**

- Aditya Rawat
- Ritish Dhar
- Tabeer Hussian

## Run on macOS or Windows

For live detection, obtain the [model weights](models/README.md) separately and place them in the checkout, then follow the setup for your platform. Once the dashboard is running, open [127.0.0.1:8000](http://127.0.0.1:8000) and connect a camera or upload a clip.

### Apple Silicon Mac

From the project root, run `./tools/start_mac.sh setup` once to install the pinned runtime with Python 3.13 and uv.

Run `./tools/start_mac.sh` or `./tools/start_mac.sh full` to launch the dashboard.

Run `./tools/start_mac.sh verify` to verify model hashes and run inference checks. The default `auto` device uses Apple Metal (MPS) when available on macOS and CPU otherwise. Pass `--device cpu` or `--device mps` to select one explicitly. See [Mac setup](SETUP.md#apple-silicon-mac).

### Windows (PowerShell)

For GPU inference, use Python 3.12 x64 and an NVIDIA GPU. Follow the [Windows setup](SETUP.md#gpu-laptop-windows-nvidia-cuda) to create and activate the virtual environment, install CUDA-enabled PyTorch, and install the project dependencies.

From the project root, verify the models and launch the dashboard.

```powershell
python tools/verify_models.py --inference --auxiliary --device cuda
python ui.py --config config/default.json --source idle --device cuda --require-gpu
```

Use `--source 0` in place of `--source idle` to open the laptop camera at launch.

### Synthetic demo on either platform

Install the lightweight dependencies in a Python 3.12 environment, then run the dashboard with synthetic video and detections. This mode runs without a GPU or model weights.

```sh
python -m pip install -r requirements-unit.lock
python ui.py --synthetic
```

### Dashboard options

Open **Alert recipients** to enroll phones. The recipient app supports private
incident clips, shared reviews, and handoff to enrolled campus security devices.
See [phone setup](SETUP.md#phone-incident-response) for HTTPS and Web Push.

Pass `--no-evidence` for live detection without creating an incident database or
saving incident photos and clips. Live alerts still appear in the dashboard.

`core/` owns processing, `scenarios/` owns fall and bag rules, `web/` contains both interfaces, and `config/` holds defaults. Model integrity metadata and numerical fixtures live in `models/`.

## Architecture and behavior

- `core/detector.py`: restricted model loading, persistent tracker lifecycle, configurable inference.
- `core/track_registry.py`: identity retention separated from fresh observations; expired state is evicted.
- `core/pipeline.py`: pipeline-owned scenario instances, generation-aware histories, common alerts, model health and complete evidence fields.
- `core/pairs.py`, `core/stgcn_adapter.py`, `core/graph.py`: bounded temporal histories, vectorized resampling/normalization, configurable inference cadence, scene candidates.
- `core/replay.py`: complete canonical evidence and tolerant field-level comparisons; streaming evidence output.
- `core/http_server.py`, `core/video_upload.py`: authenticated local control, bounded connections, streaming uploads and owned-file cleanup.
- `core/phone_push.py`: Web Push delivery through a persistent outbox with retry backoff.
- `web/`: separate dashboard HTML, CSS and JavaScript. Synthetic helpers live in `core/demo.py`.

Fight health is `UNAVAILABLE`, `WARMING_UP`, `ASSESSED`, `ERROR`, or `DISABLED`. Missing models and insufficient observations never imply `NO_FIGHT`. Group labels describe undirected interaction-graph candidates, not established attacker/victim roles.

Config precedence is file, then `VIGILANCE_*` environment, then explicit CLI flags. `fight_cfg.inference_interval_sec` defaults to 0.2 seconds; tracking and acquisition continue between model evaluations. Live inputs use a monotonic acquisition clock; files use media timestamps. `bag_separation_px` is the legacy name for the rapid-separation metadata threshold, now measured in pixels/second; abandonment timing is independent.

## Security and artifacts

The dashboard binds `127.0.0.1`. It checks Host/Origin and uses a per-launch session cookie for private reads and a header token for mutations. Source switching permits camera indices, session-owned uploads and sources explicitly configured with `--source` or `--allow-source`.

Uploads are limited to 256 MiB each and 512 MiB per session. Only application-owned upload files are removed. Connection/read deadlines and bounded concurrency prevent unlimited resource allocation. Camera URLs are redacted before logging or display.

Model deserialization never retries unrestricted pickle. YOLO requires the locked runtime's restricted loader, and runtime package auto-installation is disabled. Both auxiliary artifacts use fixed revisions and SHA-256 digests with atomic verified downloads. `models/manifest.json` lists the local release artifacts, and `models/regression.json` records a deterministic numerical fixture.

Inference runs locally. Weapon, fire, and smoke alerts are enabled by default. The dedicated [YOLOv26 fire model](https://huggingface.co/SalahALHaismawi/yolov26-fire-detection) handles fire and smoke. The surveillance model covers weapons and provides fire/smoke fallback if the dedicated model is unavailable. Weapons must meet the displayed confidence threshold for three consecutive frames. Fire and smoke require three consecutive frames at 0.85 confidence or higher. Confirmed incidents trigger Web Push for enrolled, subscribed phones when push is configured. New alerts stay in Active for at least 10 seconds and then move to Recent once detection has stopped. Use `--no-threat-download` for cached weights only, or `--no-threats` to disable all auxiliary detection.

## Validation and evaluation

```powershell
python tools/run_checks.py
python -m ruff check core scenarios config.py main.py ui.py replay.py eval_fight.py model_smoke_test.py tests tools
python tools/verify_models.py --inference --auxiliary --device cuda
python eval_fight.py --manifest evidence/val_manifest.csv
```

The CUDA-specific tests require an NVIDIA GPU. The artifact and inference verifier supports Metal and CPU on Mac. Lightweight tests check backend logic without model libraries. See [release setup](SETUP.md#ci-release-configuration).

Evaluation rejects unreadable clips by default. `--allow-partial` writes coverage/failure information and still exits nonzero. Threshold selection must use validation data separate from the final accuracy test set. Real accuracy remains dependent on labeled deployment-representative clips.

See [docs/CODEBASE_AUDIT.md](docs/CODEBASE_AUDIT.md) for this checkout's audit, cleanup, and verification results.

Diagnostics retain at most 4,096 distinct IDs: `unique_ids_capped=true` explicitly signals that `unique_ids` is a capped sample rather than an exhaustive total. Model and lightweight CI lanes enforce 70% and 60% combined coverage floors.
