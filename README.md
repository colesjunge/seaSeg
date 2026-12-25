# SeaSeg: Maritime Obstacle Segmentation for Unmanned Surface Vehicles

![CI](https://github.com/colesjunge/seaSeg/actions/workflows/ci.yml/badge.svg)

This project is oriented around training a semantic segmentation network that labels every pixel of an image produced from a boat-mounted camera as **water**, **sky**, or **obstacle**. This allows an autonomous boat to navigate its surroundings safely.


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
git clone https://github.com/colesjunge/seaSeg.git && cd seaSeg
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

## Stage 1: Data Audit

In this dataset, pixels are labeled as obstacles (0), water (1), sky (2), or ignore (255). Ignore pixels are deliberately left unlabeled (e.g. ambiguous edges or the camera boat's own hull). Some key findings, via `scripts/audit_data.py`, elaborated on further below:
- **MaSTr mismatch:** MaSTr is 51% of train but absent from val/test, and it makes train sky-heavy (36% vs 26%)
- **Small obstacles:** Validation buoys have a median resized area of just 14 pixels, highlighting the challenge of detecting small objects
- **Stretch resizing:** Resizing all images to 384×768 preserves the full scene but distorts aspect ratios and reduces object pixel area
- **Limited condition coverage:** Many validation conditions contain few independent clips, limiting the reliability of per-condition estimates and widening confidence intervals

### How to Reproduce

```bash
uv run python scripts/audit_data.py
# Outputs record the commit hash
```

### Data at a Glance

The images come from several data sources, spread unevenly between splits (train, val, test). A clip is a short continuous recording from one source. Interesting to note is the source MaSTr, which has no presence in the testing or validation data, yet is 51% of the training data (1,323 of 2,605). This motivates some analysis below without the MaSTr source included. In addition, every MaSTr image is its own clip, resulting in the source contributing no temporal grouping at all.


**Number of Images/Clips for each Data Source**

| Source | Train images (clips) | Val | Test |
| :--- | ---: | ---: | ---: |
| davimar | 140 (34) | 15 (5) | 137 (32) |
| inhouse | 542 (212) | 72 (27) | 448 (184) |
| mastr | 1,323 (1,323) | 0 (0) | 0 (0) |
| mit | 54 (17) | 10 (3) | 58 (15) |
| orca | 64 (8) | 20 (4) | 127 (17) |
| smd | 49 (14) | 15 (5) | 35 (13) |
| yt | 433 (184) | 66 (33) | 398 (179) |
| **Total** | **2,605 (1,792)** | **198 (77)** | **1,203 (440)** |


**Full table: [audit_sources.csv](results/stage1/audit_sources.csv)**


### Class Imbalance

The data source MaSTr makes the training dataset sky heavy (36% sky versus 26% in val). Removing MaSTr results in a training dataset much closer to val. Also, the amount of pixels classified as `ignore` is roughly 0.24 to 1.41% of the total pixel count.

**Labels per Group**

| Class | Train | Train (no MaSTr) | Val |
| :--- | ---: | ---: | ---: |
| Obstacle | 19.4% | 28.1% | 24.2% |
| Water | 44.4% | 47.8% | 50.0% |
| Sky | 36.2% | 24.0% | 25.8% |

**Full table: [class_frequencies.csv](results/stage1/class_frequencies.csv)**

**Class Pixel Shares by Group**
![Class shares](results/stage1/audit_class_frequencies.png)

### Input Size

Across the dataset, images have various dimensions. The current plan is to stretch images to 384x768 (2:1). Letterboxing would leave some images with blank padding up to one third of the input (e.g., 4:3 to 2:1) and cropping would instead remove that much. As a result, stretching, while distorting the image, preserves the most information. The fraction of an object's pixel area that survives the resize, `area_keep`, ranges from .07 to 1.15.

Masks are resized only through nearest-neighbor, as bilinear interpolation would invent fake labels at class boundaries. Metrics will also only be scored at original resolution.

| Width | Height | Aspect | Area keep | Train | Val | Test | Total |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 640 | 400 | 1.600 | 115.2% | 49 | 11 | 83 | 143 |
| 640 | 480 | 1.333 | 96.0% | 75 | 7 | 29 | 111 |
| 720 | 576 | 1.250 | 71.1% | 0 | 0 | 3 | 3 |
| 1278 | 958 | 1.334 | 24.1% | 1323 | 0 | 0 | 1323 |
| 1280 | 676 | 1.893 | 34.1% | 3 | 4 | 13 | 20 |
| 1280 | 702 | 1.823 | 32.8% | 3 | 0 | 7 | 10 |
| 1280 | 720 | 1.778 | 32.0% | 446 | 71 | 426 | 943 |
| 1280 | 1024 | 1.250 | 22.5% | 54 | 10 | 58 | 122 |
| 1440 | 1080 | 1.333 | 19.0% | 0 | 0 | 2 | 2 |
| 1920 | 1080 | 1.778 | 14.2% | 509 | 79 | 441 | 1029 |
| 1920 | 1440 | 1.333 | 10.7% | 3 | 1 | 3 | 7 |
| 2208 | 1242 | 1.778 | 10.8% | 140 | 15 | 137 | 292 |
| 2688 | 1520 | 1.768 | 7.2% | 0 | 0 | 1 | 1 |

**Full table: [audit_aspect_size.csv](results/stage1/audit_aspect_size.csv)**

### Small Obstacles

The thresholds below refer to 4x4, 8x8, and 16x16 cells. The resized areas are approximate as they were scaled by the resize factor, not measured on the resized masks. Some obstacles to highlight (in the val dataset) include the **buoys**, whose median area shrinks to 14-px, **swimmer** who shrink to 38-px, and **boat/ship** which becomes 170-px. Overall, in the val dataset the median obstacle covers 88-px.

As a result for a stride-16 backbone at 384x768, each cell will be 16x16. A 14 px buoy will fill about 1/18 of one cell, which is expected to result in low recall (this will also be the case for animals, and other). In addition, the MaCVi rules that a detection only counts if more than 70% of the mask is covered. A 14-px buoy needs about 10 correctly predicted pixels. *As a result recall will be reported per category, and higher resolution decoder features will be explored.*

| Category | n | Median area (px) | < 16 px | < 64 px | < 256 px |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Train** | | | | | |
| Animal | 361 | 13 | 56.2% | 87.8% | 97.2% |
| Boat/ship | 5,921 | 147 | 15.2% | 35.4% | 58.6% |
| Buoy | 1,568 | 14 | 54.9% | 81.3% | 91.6% |
| Float | 23 | 266 | 0.0% | 0.0% | 47.8% |
| Other | 501 | 23 | 43.5% | 82.6% | 95.2% |
| Paddle board | 154 | 300 | 1.3% | 15.6% | 45.5% |
| Row boats | 444 | 142 | 12.8% | 34.0% | 61.3% |
| Swimmer | 349 | 29 | 33.8% | 63.0% | 85.1% |
| **Train (all)** | **9,321** | **71** | **25.3%** | **48.2%** | **68.5%** |
| **Validation** | | | | | |
| Animal | 30 | 14 | 50.0% | 93.3% | 100.0% |
| Boat/ship | 786 | 170 | 7.0% | 32.8% | 56.2% |
| Buoy | 125 | 14 | 56.0% | 84.0% | 97.6% |
| Float | 3 | 7,978 | 0.0% | 0.0% | 33.3% |
| Other | 73 | 11 | 58.9% | 84.9% | 94.5% |
| Paddle board | 30 | 202 | 6.7% | 20.0% | 53.3% |
| Row boats | 34 | 257 | 5.9% | 26.5% | 50.0% |
| Swimmer | 26 | 38 | 30.8% | 65.4% | 80.8% |
| **Validation (all)** | **1,107** | **88** | **17.6%** | **43.8%** | **64.9%** |

**Full table: [audit_small_obstacle_sizes.csv](results/stage1/audit_small_obstacle_sizes.csv)**

**Obstacle Sizes Before/After Resize**
![Obstacle Sizes](results/stage1/audit_obstacle_sizes_histogram.png)


### Conditions

The decided reporting rule requires ≥ 10 images and ≥ 5 clips. This is the criteria for whether a per-condition score appears in the results, and is fixed before any model has been trained. As the confidence intervals are derived from a cluster bootstrap resampling clips, a floor of five clips provides at least 126 distinct resamples, improving robustness. At least 10 images was decided as a floor for proportions. With this threshold, per condition rates are still coarse, and a Wilson 95% CI with p = 0.5 (an observed rate of 5 out of 10) is about 23.7%–76.3% (±26.3 points).

Seven images have unlabeled attributes (null, not none).

| Attribute | Condition | Images (n) | Clips (n) | Reportable |
| :--- | :--- | ---: | ---: | :---: |
| Scene type | Sea-like | 119 | 52 | ✓ |
| Scene type | River-like | 79 | 31 | ✓ |
| Lighting | Day-like | 184 | 73 | ✓ |
| Lighting | Dusk-like | 9 | 6 | ✗ |
| Lighting | Night-like | 5 | 2 | ✗ |
| Reflections | Moderate | 103 | 47 | ✓ |
| Reflections | None | 84 | 43 | ✓ |
| Reflections | Heavy | 10 | 6 | ✓ |
| Reflections | Unlabeled | 1 | 1 | ✗ |
| Waves | Moderate | 173 | 70 | ✓ |
| Waves | Still | 23 | 9 | ✓ |
| Waves | Rough | 2 | 1 | ✗ |
| Extra dark | True | 26 | 13 | ✓ |
| Extra bright | True | 6 | 4 | ✗ |
| Glitter | True | 16 | 7 | ✓ |
| Dirty lens | True | 6 | 2 | ✗ |
| Wakes | True | 18 | 10 | ✓ |
| Rain | True | 0 | 0 | ✗ |
| Fog | True | 12 | 7 | ✓ |
| Plants/debris | True | 6 | 4 | ✗ |

**Full table: [audit_attributes.csv](results/stage1/audit_attributes.csv)**

**Image Counts by Attribute**
![Attribute Counts](results/stage1/audit_attributes_val.png)

### Evaluation Units

The validation set contains 198 images across 77 clips. Of these, 47 clips contain only 1–2 images, while one outlier clip contains 11. Because images from the same clip are correlated, confidence intervals will use a cluster bootstrap. This will entail repeatedly resampling whole clips, recomputing the associated metrics, and estimating the confidence interval from the distribution of results. Resampling clips rather than individual images accounts for within-clip similarity and avoids overstating the effective sample size. As a result, uncertainty is driven more by the 77 assumed independent clips than the 198 images, and per-condition confidence intervals will be wide.

*The 77 clips are assumed independent, but a video-level sensitivity check is planned.*

**Validation Images per Clip Sequence**
![Validation Images per Sequence](results/stage1/audit_images_per_clip.png)


### Sample Overlays

Due to the terms for the LaRS dataset, the overlay images are generated locally and not published. However, a random sample of 20 images balanced across sources, can be created through `scripts/audit_data.py`. The list of sampled stems in this stage can be seen under `results/stage1/sample_overlays.csv`, with a seed of `42`. Some frames include the camera boat's own hull (labeled ignore).


### Limitations Summarized
- **Train/val source mismatch:** 1,323 of 2,605 LaRS train images are MaSTr1325 (mastr_*, all 1278×958, 4:3). MaSTr has zero val or test images. Val/test performance reflects only the non-MaSTr sources
- **Possible MODS overlap with MaSTr:** MaSTr images were captured near Koper, Slovenia. Some MODS sequence names (kope, stru) could refer to Koper/Strunjan. *Need to check in future (unverified right now), but this could suggest the MODS evaluation is not fully zero-shot*
- **MaSTr shifts class balance:** Full train dataset is sky-heavy (36% of labeled pixels vs 26% in val) because of MaSTr
- **Aspect distortion:** Stretching images results in the deployed model seeing distorted geometry. *Will look into ablation tests to account for this*
- **Small Obstacles at 384×768:** Objects keep only ~11–14% of their original pixel area after resizing from 1080p-class frames. The smallest swimmers/buoys may fall below what the model can resolve
- **Small val set:** With 198 images in 77 clips, the confidence intervals will be wide. Per-condition subsets are even smaller
- **Few clusters per condition:** Rare reportable conditions (heavy reflections, fog, glitter, wakes, still water, extra dark) have only 6–13 val clips, so their bootstrap confidence intervals are approximate and will likely be too narrow. Several conditions (dusk, night, reflections, rough waves, extra bright, dirty lens, rain, plants/debris) can't be evaluated on val at all (rain has zero val images as well)
- **Own vessel ignore regions:** The camera boat's own hull is labeled ignore. Model output there is unsupervised as a result
- **Test labels withheld:** LaRS test is scoreable only via the evaluation server
