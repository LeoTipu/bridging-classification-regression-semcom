# CMT-SemCom: Bridging Classification and Regression in Cooperative Multi-Task Semantic Communication

Code accompanying my M.Sc. thesis, *"Bridging Classification and Regression in
Cooperative Multi-Task Semantic Communication"*, University of Bremen,
Communication and Information Technology (July 2026).

## Overview

Existing semantic communication frameworks that jointly process multiple
tasks (CMT-SemCom) have so far been limited to classification-only tasks,
evaluated on simple datasets like MNIST. This thesis extends CMT-SemCom to
**unify classification and regression** in a single cooperative multi-task
framework, and evaluates it on a real-world, complex dataset.

CMT-SemCom jointly performs three tasks over a simulated AWGN channel:

- **Task 1 — Multi-class semantic segmentation** (classification): assigns
  one of 5 classes (road, sidewalk, building, car, otherwise) to each pixel
- **Task 2 — Depth estimation** (regression): predicts a continuous depth
  value per pixel
- **Task 3 — Binary building segmentation** (classification): pixel-wise
  building / not-building labeling

trained and evaluated on the [Cityscapes dataset](https://www.cityscapes-dataset.com/)
(2,975 training / 500 validation images), using TensorFlow/Keras.

**Architecture.** A shared Common Unit (CU) extracts a joint semantic
representation, and task-specific Specific Units (SUs) handle joint
semantic-channel coding per task. Five CU/SU configurations were analyzed
to study the trade-off between shared representation learning and
task-specific processing; **CMT-CU5/SU4 achieved the best overall
performance** across all three tasks.

**Training objective.** A unified information-theoretic objective combines
cross-entropy loss (classification tasks) and MSE loss (regression task),
derived from the negative log-likelihood of categorical, Bernoulli, and
fixed-variance Gaussian decoders respectively.

**Benchmarks.** CMT-SemCom is compared against:
- Three single-task semantic communication baselines (matched encoder
  parameter budget, identical decoder per task)
- A classical digital task-agnostic communication pipeline
  (JPEG compression + LDPC channel coding + QAM modulation)

**Result.** CMT-SemCom outperformed the single-task baselines and
significantly outperformed the digital task-agnostic benchmark,
particularly at low SNR.

## Repository structure

```
src/
├── cmt_semcom/                    # Main proposed CMT-SemCom model (training + eval)
│   └── train.py
├── baselines/                     # Multi-task-without-SU and single-task baselines
│   ├── mt_without_su.py
│   ├── st_segmentation.py
│   ├── st_binary_segmentation.py
│   └── st_depth.py
├── digital_baseline/              # Classical JPEG-LDPC-QAM digital comparison
│   ├── digital_complete.py
│   ├── feasibility_jpeg.py
│   ├── feasibility_ldpc.py
│   └── train_channel1024_model.py # Trains the SU_DIM=1024, 0dB-trained
│                                   # model used as the semantic-comm
│                                   # reference point in digital_complete.py
└── utils/
    └── paths.py                   # Loads dataset/model paths from configs/paths.yaml

configs/
└── paths.yaml                     # Central dataset + saved-model path configuration

figures/                           # Result plots referenced in the Results section below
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
python src/cmt_semcom/train.py                        # main proposed model
python src/baselines/mt_without_su.py                  # multi-task ablation
python src/baselines/st_segmentation.py                # single-task: segmentation
python src/baselines/st_binary_segmentation.py
python src/baselines/st_depth.py
python src/digital_baseline/train_channel1024_model.py # trains model for digital baseline comparison
python src/digital_baseline/digital_complete.py        # JPEG-LDPC-QAM baseline
python src/digital_baseline/feasibility_jpeg.py
python src/digital_baseline/feasibility_ldpc.py
```

All dataset paths are resolved automatically from `configs/paths.yaml` -
no need to edit the scripts themselves.

## Results

**CMT-SemCom vs. single-task baselines**
![CMT-SemCom vs single-task baselines](figures/single_vs_cmtsemcom.png)

**CMT-SemCom vs. digital task-agnostic benchmark**
![CMT-SemCom vs digital JPEG-LDPC-QAM benchmark](figures/digital_benchmark_vs_cmtsemcom.png)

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
