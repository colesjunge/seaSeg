# SeaSeg: Maritime Obstacle Segmentation for Unmanned Surface Vehicles

![CI](https://github.com/colesjunge/seaSeg/actions/workflows/ci.yml/badge.svg)

This project is oriented around training a semantic segmentation network that labels every pixel of an image produced from a boat-mounted camera as **water**, **sky**, or **obstacle**. This allows an autonomous boat to navigate its surroudnings safely.


## Motivation
Unmanned Surface Vehicles (USVs) have become central to recent naval combat and rescue missions, as seen in [Ukraine](https://apnews.com/article/libya-russia-vessel-drone-benghazi-59f6f304f3053c69c8cc890138a94d1b) and [Iran](https://www.navytimes.com/flashpoints/2026/12/04/us-f-16-goes-down-near-iran-pilot-rescued-by-drone-boat-report/). They must be able to perceive their surroundings using low-power hardware and without relying on data links. This project is a smaller version of this problem, drawing inspiration from the [MaCVi USV embedded segmentation challenge](https://www.macvi.org/workshop/cvpr/challenges/usv_seg_emb), which requires models to run above 30 FPS at 384×768 after INT8 quantization on an edge
device. The following holds for this project:
- **Train** on [LaRS](https://lojzezust.github.io/lars-dataset), a diverse maritime dataset of lakes, rivers, and seas (details in [data/README.md](data/README.md)).
- **Test generalization** zero-shot on MODS, a separate, similar dataset that the model never sees during training or tuning.
- **Deploy** as an INT8 Core ML model that runs in real time on Apple silicon, using the same export-and-quantize workflow a fielded system would run through TensorRT on an NVIDIA Jetson.


> Note: This README.md will grow and eventually be split/better organized into a separate RESULTS.md; For now this will be a running summary of each stage

## Stage 0: Setup

### What Was Set Up
- **Environment:** Python 3.12 managed by [uv](https://docs.astral.sh/uv/); every dependency version is pinned in `uv.lock`, so the environment can be rebuilt exactly.
- **Configuration:** dataset paths and label conventions live in `configs/data.yaml`; all paths resolve relative to the repo root.
- **Data verification:** `scripts/verify_data.py` checks each split's image count, confirms every listed image has its mask, and confirms every mask is a single-channel `uint8` array containing only valid labels. It exits with an error code if any check fails.
- **Tests:** `pytest` unit tests for every verification function.
- **CI:** GitHub Actions runs linting (`ruff`) and the test suite on every push.
- **Pre-commit hooks:** formatting and lint checks, plus a guard that blocks large files (data, checkpoints) from being committed.

### Quickstart
```bash
git clone <repo-url> && cd <repo>
uv sync # requires uv: https://docs.astral.sh/uv/
# download LaRS and place it as described in data/README.md
uv run python scripts/verify_data.py
uv run pytest
```

### What The Data Check Found
| Split | Images | Semantic masks | Role |
| --- | ---: | ---: | --- |
| train | 2,605 | 2,605 | Training |
| val | 198 | 198 | Validation |
| test | 1,203 | none | Labels withheld by the LaRS authors; scored through their evaluation server |

All 2,803 masks are single-channel `uint8` images containing only the values
0 (obstacle), 1 (water), 2 (sky) and 255 (ignore). No images or masks are missing.

### Tests
Due to the LaRS and MODS licensing terms which do not allow redistributing data, all tests (pytest / CI) use synthetic images generated at runtime.
