<div align="center">

# SAGE-AD

### Semantic-Guided Anomaly Detection with Gaussian Pseudo Anomalies

Training-free few-shot industrial anomaly detection with semantic guidance.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CLIP](https://img.shields.io/badge/Backbone-CLIP-6A5ACD)](https://github.com/openai/CLIP)
[![Method](https://img.shields.io/badge/Method-SGFG%20%2B%20Gaussian-2E8B57)](#how-it-works)

</div>

---

SAGE-AD learns what an anomaly may look like from only a few normal support
images. Instead of perturbing features blindly, it uses object semantics to
identify meaningful foreground regions and injects Gaussian feature noise only
where defects are likely to matter.

This repository is the clean release of our complete method:

> **CLIP semantics + CNN textures + OMFF + SGFG Gaussian pseudo anomalies +
> dual memory banks + text-guided scoring**

## Why SAGE-AD?

Industrial anomaly detection often has abundant normal samples but few or no
real defects. A useful pseudo anomaly should therefore be:

- **Object-aware**, so perturbations stay on meaningful regions.
- **Feature-level**, so no handcrafted image defects are required.
- **Training-free**, so the method remains practical in few-shot settings.
- **Complementary to normal memory**, so abnormal evidence can improve image
  scoring without destabilizing pixel localization.

## How It Works

```mermaid
flowchart LR
    A["Normal support images"] --> B["Frozen CLIP<br/>semantic features"]
    A --> C["Frozen WideResNet<br/>texture features"]
    T["Object text prompts"] --> D["Semantic foreground guidance"]
    B --> E["OMFF"]
    C --> E
    D --> E
    E --> N["Normal memory bank"]
    D --> G["SGFG mask"]
    E --> G
    G --> P["Gaussian feature perturbation"]
    P --> M["Pseudo-anomaly memory bank"]
    N --> S["Dual-memory anomaly scoring"]
    M --> S
    S --> R["Image and pixel anomaly scores"]
```

The normal memory bank remains the basis for stable pixel localization, while
the pseudo-anomaly memory bank contributes additional evidence for image-level
anomaly scoring.

## Highlights

| | |
| --- | --- |
| Training-free | Uses frozen CLIP and WideResNet encoders |
| Few-shot ready | Supports 1-shot, 2-shot, 4-shot, and custom settings |
| Semantic-guided | Perturbs object-relevant feature regions selected by SGFG |
| Dual memory | Models both normality and pseudo abnormality |
| Multi-level metrics | Reports I-AUROC, I-AUPR, P-AUROC, and P-PRO |
| Clean release | Contains only the complete SGFG + Gaussian method |

## Quick Start

### Install

```bash
pip install -r requirements.txt
```

The code has been verified in a Conda environment named `clip`.

### Prepare checkpoints

```text
checkpoints/
|-- ViT-L-14-336px.pt
`-- wide_resnet50_2-95faca4d.pth
```

### Prepare datasets

The runner supports MVTec AD, VisA, MPDD, and BTAD.

```text
data/
|-- mvtec/
|-- visa/
|-- mpdd/
`-- btad/
```

Example category layout:

```text
data/mvtec/bottle/
|-- train/good/
|-- test/good/
|-- test/broken_large/
`-- ground_truth/broken_large/
```

### Run

```bash
python run.py --dataset visa --shots 2 --runs 5
```

Save anomaly heatmaps:

```bash
python run.py --dataset visa --shots 2 --runs 5 --save_heatmaps
```

Use custom paths:

```bash
python run.py \
  --data_root /path/to/data \
  --dataset mvtec \
  --shots 1 \
  --clip_path /path/to/ViT-L-14-336px.pt \
  --wrn_path /path/to/wide_resnet50_2-95faca4d.pth
```

## Results

Experiment outputs are written to:

```text
results/SAGE_AD_ours_sgfg_gaussian/<dataset>/<shot>shot/
```

| Output | Content |
| --- | --- |
| `*.xlsx` | Complete experiment workbook |
| `*_summary.csv` | Mean and standard deviation across runs |
| `*_run_summary.csv` | Run-level metrics |
| `*_class_results.csv` | Category-level metrics |
| `results.txt` | Human-readable run log |
| `heatmaps/` | Optional anomaly visualizations |

## Code Map

```text
sagead-sgfg-gaussian/
|-- run.py                  # Command-line entry point
|-- requirements.txt        # Python dependencies
|-- checkpoints/            # Pretrained model weights
|-- data/                   # Dataset root
`-- sagead/
    |-- config.py           # Settings and dataset hyperparameters
    |-- datasets.py         # Dataset loading and masks
    |-- prompts.py          # Object, normal, and anomaly prompts
    |-- models.py           # OMFF feature extractor and memory banks
    |-- sgfg.py             # SGFG Gaussian pseudo anomalies
    |-- metrics.py          # PRO and score utilities
    |-- evaluation.py       # Image- and pixel-level evaluation
    `-- runner.py           # Experiment orchestration and export
```

## Common Options

| Argument | Meaning | Default |
| --- | --- | --- |
| `--dataset` | `mvtec`, `visa`, `mpdd`, or `btad` | `visa` |
| `--category` | Category name or `all` | `all` |
| `--shots` | Number of normal support images | `2` |
| `--runs` | Number of repeated runs | `5` |
| `--device` | PyTorch device | CUDA when available |
| `--img_size` | Input image size | `518` |
| `--batch_size` | Evaluation batch size | `16` |
| `--save_heatmaps` | Save anomaly visualizations | disabled |

Use `python run.py --help` for the full command-line interface.

## Citation

Citation information will be added with the paper release.

## Acknowledgements

This implementation builds on
[OpenAI CLIP](https://github.com/openai/CLIP),
[PyTorch](https://pytorch.org/), and
[TorchVision](https://pytorch.org/vision/stable/index.html).
