# Model artifacts

The canonical release hashes are in [manifest.json](manifest.json). Model binaries are local to the checkout and excluded from Git.

| Checkpoint | Runtime use |
| --- | --- |
| `yolo/yolo26m-pose.pt` | Person boxes, tracking, and COCO-17 keypoints |
| `stgcnpp/best_fight_stgcnpp_v1.pth` | Trained binary fight classifier in the full dashboard |
| `yolo/yolo26m.pt` | COCO object detection, including optional bag detection |
| `surveillance/*_best.pt` | Weapon detection and fallback fire/smoke detection |
| `fire/*_best.pt` | Dedicated fire/smoke detection |

On Mac, use `./tools/start_mac.sh verify` to check approved hashes and run inference checks. Run `python tools/verify_models.py` for a hash-only check of the manifest. Run `python tools/verify_models.py --inference --auxiliary --device cuda` to test on an NVIDIA machine. The numerical fixtures in [regression.json](regression.json) check deterministic runtime behavior.

Both auxiliary models use pinned revisions and hashes recorded in `core/threat_detection.py`. The verifier can provision and hash-check the [surveillance model](https://huggingface.co/xDevine/yolo11s-multiclass-surveillance-detection) and [fire model](https://huggingface.co/SalahALHaismawi/yolov26-fire-detection) using `--auxiliary`.

Bag detection is optional. Enable `enable_bag` and set `det_weights` or `VIGILANCE_DET_WEIGHTS` to `models/yolo/yolo26m.pt`.
