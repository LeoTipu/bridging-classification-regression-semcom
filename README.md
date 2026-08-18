# CMT-SemCom: Bridging Classification and Regression in Cooperative Multi-Task Semantic Communication

Code accompanying my M.Sc. thesis, *"Bridging Classification and Regression in
Cooperative Multi-Task Semantic Communication"*, University of Bremen,
Communication and Information Technology (July 2026).

## Overview

CMT-SemCom is a multi-task deep learning framework for semantic
communication that jointly performs:
- **Task 1: Semantic segmentation** (5 classes)
- **Task 2: Depth estimation**
- **Task 3: Binary building segmentation**

over a simulated AWGN channel, trained and evaluated on the Cityscapes
dataset using TensorFlow/Keras. The thesis compares several architecture
variants (Broadcast, Channel-Aware, Split Structure) against single-task
baselines and a classical JPEG + LDPC + QAM digital communication pipeline.

## Repository structure

```
src/
├── cmt_semcom/          # Main proposed CMT-SemCom model (training + eval)
│   └── train.py
├── baselines/           # Multi-task-without-SU and single-task baselines
│   ├── mt_without_su.py
│   ├── st_segmentation.py
│   ├── st_binary_segmentation.py
│   └── st_depth.py
├── digital_baseline/    # Classical JPEG-LDPC-QAM digital comparison
│   ├── digital_complete.py
│   ├── feasibility_jpeg.py
│   └── feasibility_ldpc.py
└── utils/
    └── paths.py         # Loads dataset paths from configs/paths.yaml

configs/
└── paths.yaml           # Central dataset path configuration
```

## Setup

```bash
git clone https://github.com/LeoTipu/bridging-classification-regression-semcom.git
cd bridging-classification-regression-semcom
pip install -r requirements.txt
```

## Data setup

This project uses the [Cityscapes dataset](https://www.cityscapes-dataset.com/).
It is not included in this repository due to licensing — you'll need to
download it yourself (free registration required).

**1. Download these packages from the Cityscapes website:**
- `leftImg8bit_trainvaltest.zip` (RGB images)
- `gtFine_trainvaltest.zip` (semantic segmentation labels)
- `disparity_trainvaltest.zip` (depth/disparity maps)

**2. Unzip and rename folders to match the structure expected by this repo:**

| Official Cityscapes folder | Rename to |
|---|---|
| `leftImg8bit/train` | `cityrgb/train` |
| `leftImg8bit/val` | `cityrgb/val` |
| `gtFine/train` | `Cityfine/train` |
| `gtFine/val` | `Cityfine/val` |
| `disparity/train` | `disparity/train` |
| `disparity/val` | `disparity/val` |

**3. Place the renamed folders here:**

```
data/nyu_data/data/
├── cityrgb/
│   ├── train/
│   └── val/
├── Cityfine/
│   ├── train/
│   └── val/
└── disparity/
    ├── train/
    └── val/
```

**4. (Optional) Point to a different location:**
If you'd rather keep the dataset elsewhere, edit `data_root` in
`configs/paths.yaml` instead of moving files:

```yaml
data_root: "./data/nyu_data/data"
```

## Usage

Each script can be run directly once the dataset is in place:

```bash
python src/cmt_semcom/train.py              # main proposed model
python src/baselines/mt_without_su.py        # multi-task ablation
python src/baselines/st_segmentation.py      # single-task: segmentation
python src/baselines/st_binary_segmentation.py
python src/baselines/st_depth.py
python src/digital_baseline/digital_complete.py   # JPEG-LDPC-QAM baseline
python src/digital_baseline/feasibility_jpeg.py
python src/digital_baseline/feasibility_ldpc.py
```

All dataset paths are resolved automatically from `configs/paths.yaml` -
no need to edit the scripts themselves.

## Results

_(Add a summary table or SNR-sweep plot here, e.g. exported from your
thesis's TikZ figures as a PNG in `figures/`.)_

## Citation

If you use this code, please cite:

```
Mohammad Siddiqur Rahman, "Bridging Classification and Regression in
Cooperative Multi-Task Semantic Communication," M.Sc. Thesis,
University of Bremen, 2026.
```

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE)
for details. Note: check with your university/supervisor on any
institutional IP policy before publishing thesis-derived code publicly,
if you haven't already.
