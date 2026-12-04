# Data

This folder holds the datasets used by SeaSeg. **No dataset files are committed to this repository.**
Everything under `data/` except this README is listed in `.gitignore`. To reproduce the results, download each
dataset from its official source (links below) and place it at the listed path.

| Dataset | Version | Local path | Role in this project | License / terms |
| --- | --- | --- | --- | --- |
| LaRS | v1.0.0 | `data/raw/LaRS/lars_v1.0.0_*` | Training and validation | CC BY-NC 4.0, plus LaRS terms of use (research only, no redistribution) |
| MODS | Release from the official evaluation repo | `data/raw/mods/` | Held-out test only (never used for training or tuning) | No license stated by the authors; treated as research-only, no redistribution |

---

## LaRS — Lakes, Rivers and Seas

- **Source:** https://lojzezust.github.io/lars-dataset/ (download requires a short registration form)
- **Terms of use:** https://lojzezust.github.io/lars-dataset/terms.html
- **Creators:** Lojze Žust, Janez Perš, Matej Kristan — ViCoS Lab, University of Ljubljana, Slovenia
- **Copyright:** © 2023 ViCoS Lab, University of Ljubljana
- **Files used:**
  - `lars_v1.0.0_images.zip` (single-frame images, train / val / test)
  - `lars_v1.0.0_annotations.zip` (semantic, panoptic and attribute annotations, train / val)
  - `lars_v1.0.0_images_seq.zip` (sequence frames; Stage 6 only)

### License and terms (summary — the terms page is authoritative)

- Images and annotations are released under **Creative Commons Attribution-NonCommercial 4.0 (CC BY-NC 4.0)**.
- Use is limited to **scientific work** on developing and testing computer vision for maritime obstacle detection,
  including related publications and presentations. **No commercial use.**
- **No redistribution:** the images and annotations may not be shared directly with third parties. Anyone who wants
  the data should get it from the official LaRS page.
- **Results** derived from the dataset (metrics, trained models, plots) may be shared, as long as the original
  images or annotations cannot be recovered from them.
- Images may be used in publications and presentations; the user is responsible for any data-protection and
  licensing issues that arise.
- Faces in the images are blurred. Do not try to identify people; report anonymization failures to
  `lars.dataset@gmail.com` (subject: "LaRS data issues").

### How this repository complies

- No LaRS images or annotations are committed, including in `tests/fixtures/` (test fixtures are synthetic).
- Only derived results are published: metrics, plots, trained weights, and a small number of prediction overlays
  in the README for illustration.
- The project is a non-commercial, personal research portfolio.

### Citation

```bibtex
@InProceedings{Zust2023LaRS,
  title     = {LaRS: A Diverse Panoptic Maritime Obstacle Detection Dataset and Benchmark},
  author    = {{\v{Z}}ust, Lojze and Per{\v{s}}, Janez and Kristan, Matej},
  booktitle = {International Conference on Computer Vision (ICCV)},
  year      = {2023}
}
```

---

## MODS — Marine Obstacle Detection and Segmentation Benchmark

- **Source:** evaluation code and dataset download link at https://github.com/bborja/mods_evaluation
  (project page: https://vicos.si/resources/mods_dataset)
- **Creators:** Borja Bovcon, Jon Muhovič, Duško Vranac, Dean Mozetič, Janez Perš, Matej Kristan —
  University of Ljubljana, Slovenia
- **Contents:** about 81k stereo images with on-board IMU data and over 60k annotated objects; dynamic obstacles
  are annotated with bounding boxes and static obstacles (shore, piers) with water-edge boundaries.

### License and terms

As of 2026-12-03, neither the MODS evaluation repository nor the ViCoS project page states a license for
the dataset. Without an explicit license, this project treats MODS as **all rights reserved by the authors** and
follows the same conservative rules as LaRS:

- used only for non-commercial research and evaluation;
- not redistributed (no images or annotations are committed or re-hosted);
- only derived results (metrics, plots) are published.

If the downloaded archive contains a `LICENSE` or terms file, it takes precedence over this note; record its name
and terms here. Questions about terms should go to the authors via the ViCoS Lab (University of Ljubljana).

### Citation

```bibtex
@article{bovcon2021mods,
  author  = {Bovcon, Borja and Muhovi{\v{c}}, Jon and Vranac, Du{\v{s}}ko and Mozeti{\v{c}}, Dean and Per{\v{s}}, Janez and Kristan, Matej},
  title   = {MODS -- A USV-oriented object detection and obstacle segmentation benchmark},
  journal = {IEEE Transactions on Intelligent Transportation Systems},
  year    = {2021},
  note    = {arXiv:2105.02359}
}
```

---

## Folder layout

```
data/
  README.md            # this file (committed)
  raw/                 # original downloads, unmodified (gitignored)
    lars/
    lars_sequences/
    mods/
  processed/           # resized / cached versions made by scripts (gitignored)
```

## Verifying the download

Run `scripts/verify_data.py` (created in Stage 0) to check that the expected folders exist and print file counts
per split.
