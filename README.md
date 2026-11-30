# MGMANet

Official implementation of **MGMANet: Multi-domain Gaussian Multi-scale Attention Network for Multi-frame Infrared Small Target Detection**.

## Overview

MGMANet is a two-stage multi-frame infrared small target detection (ISTD) framework built upon YOLOX/YOLOV (`depth = 0.33`, `width = 0.50`, `T = 32` frames, `576 × 576` video input resolution):

| Paper Module | Source File | Main Classes |
|---|---|---|
| **MDFI** (Multi-Field Feature Interaction) | `yolox/models/darknet.py`, `yolox/models/vmambanew.py` | `SFnet`, `MFFI`, `FSA`, `Adaptive_global_filter`, `SpatialAttention`, `SS2D` |
| **MSHAF** (Multi-Scale Hybrid Attention Fusion) | `yolox/models/yolo_pafpn.py` | `MSHAF` |
| **CSCF** (Cross-layer Space-Channel Fusion, reused from [SSTFNet](https://doi.org/10.1016/j.infrared.2026.107012)) | `yolox/models/yolo_pafpn.py` | `CSCF`, `PAFPN` |
| **GSTA** (Gaussian Spatio-Temporal Attention) | `yolox/models/yolovp_msa.py` | `GSTA`, `YOLOXHead` |
| **Model Wrapper** | `yolox/models/yolox.py`, `yolox/models/myolox.py` | `YOLOX` |

## Repository Structure

```text
MGMANet/
├── exps/
│   ├── default/yolox_s.py        # Stage 1: Single-frame detector config (MDFI + MSHAF + CSCF)
│   └── yolov/
│       ├── yolov_base.py         # Stage 2: Multi-frame base config
│       └── yolov_s.py            # Stage 2: MGMANet multi-frame config (+ GSTA)
├── tools/
│   ├── train.py                  # Stage 1 training
│   ├── eval.py                   # Stage 1 evaluation
│   ├── vid_train.py              # Stage 2 multi-frame training
│   ├── vid_eval.py               # Stage 2 multi-frame evaluation
│   └── vid_demo.py               # Multi-frame video / sequence inference demo
├── yolox/                        # Core framework (models, data, core, evaluators, exp, utils)
├── kernels/
│   └── selective_scan/           # CUDA C++ extension for 2D Selective Scan (SS2D)
├── weights/                      # Pretrained checkpoints (hosted via GitHub Releases if >100 MB)
├── results/
│   └── MGMANet_IRDST/            # Stage 2 IRDST training log and TensorBoard curves
├── requirements.txt
├── setup.cfg
├── setup.py
└── LICENSE
```

## Installation

1. Create a Python environment and install PyTorch matching your CUDA toolkit:

```bash
conda create -n mgmanet python=3.8 -y
conda activate mgmanet
# Install PyTorch & TorchVision matching your CUDA version, e.g.:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

2. Install Python dependencies and register the package:

```bash
pip install -r requirements.txt
pip install -e . --no-build-isolation
```

3. (Recommended on Linux + CUDA) Compile the selective-scan CUDA extension for fast `SS2D` execution:

```bash
cd kernels/selective_scan
pip install . --no-build-isolation
cd ../..
```

> If `selective_scan_cuda_oflex` or `mamba-ssm` is not installed, `yolox/models/csms6s.py` automatically falls back to pure-PyTorch `selective_scan_torch`.

## Dataset Preparation

Organize **IRDST** or **ITSDT-15K** under `datasets/` (or override paths in `yolox/exp/yolox_base.py` / `exps/yolov/yolov_base.py` / CLI `opts`):

```text
datasets/
├── IRDST/
│   ├── Data/
│   │   ├── train/
│   │   └── val/
│   ├── annotations/
│   │   ├── IRDST_instances_train2017.json
│   │   └── IRDST_instances_test2017.json
│   ├── Annotations/                     # Per-frame XML annotations for Stage 2
│   ├── train.npy
│   └── val.npy
└── ITSDT-15K/
    ├── Data/
    │   ├── train/
    │   └── val/
    ├── annotations/
    │   ├── instances_train2017.json
    │   └── instances_test2017.json
    ├── Annotations/                     # Per-frame XML annotations for Stage 2
    ├── train.npy
    └── val.npy
```

## Training & Evaluation

### Stage 1: Single-Frame Base Detector (`MDFI + MSHAF + CSCF`)

```bash
# Train Stage 1
CUDA_VISIBLE_DEVICES=0 python tools/train.py \
    -f exps/default/yolox_s.py \
    -d 1 -b 8 \
    -expn mgmanet_stage1

# Evaluate Stage 1
CUDA_VISIBLE_DEVICES=0 python tools/eval.py \
    -f exps/default/yolox_s.py \
    -c YOLOX_outputs/mgmanet_stage1/best_ckpt.pth \
    -d 1 -b 32
```

### Stage 2: Multi-Frame MGMANet (`+ GSTA`)

```bash
# Train Stage 2 initialized from Stage-1 checkpoint
CUDA_VISIBLE_DEVICES=0 python tools/vid_train.py \
    -f exps/yolov/yolov_s.py \
    -c YOLOX_outputs/mgmanet_stage1/best_ckpt.pth \
    -d 1 -b 32 \
    -expn mgmanet_stage2

# Evaluate Stage 2
CUDA_VISIBLE_DEVICES=0 python tools/vid_eval.py \
    -f exps/yolov/yolov_s.py \
    -c YOLOX_outputs/mgmanet_stage2/best_ckpt.pth \
    -d 1 --gframe 32 --tsize 576
```

### Inference Demo

```bash
CUDA_VISIBLE_DEVICES=0 python tools/vid_demo.py \
    -f exps/yolov/yolov_s.py \
    -c weights/mgmanet_stage2_irdst_best_ckpt.pth \
    --path /path/to/video_or_image_dir \
    --conf 0.25 --nms 0.5 --tsize 512
```

## Pretrained Weights

Pretrained checkpoints are hosted on [GitHub Releases (`v1.0.0`)](https://github.com/lifhdf/MGMANet/releases/tag/v1.0.0). Download them and place them under `weights/`:

| Stage | Dataset | Checkpoint File | Size | Download | Description |
|---|---|---|---|---|---|
| Stage 1 | IRDST | `weights/mgmanet_stage1_irdst_best_ckpt.pth` | 291.7 MB | [GitHub Release](https://github.com/lifhdf/MGMANet/releases/download/v1.0.0/mgmanet_stage1_irdst_best_ckpt.pth) | Single-frame detector (`MDFI + MSHAF + CSCF`) |
| Stage 2 | IRDST | `weights/mgmanet_stage2_irdst_best_ckpt.pth` | 246.8 MB | [GitHub Release](https://github.com/lifhdf/MGMANet/releases/download/v1.0.0/mgmanet_stage2_irdst_best_ckpt.pth) | Full multi-frame `MGMANet` (`+ GSTA`, corresponds to `results/MGMANet_IRDST/best_ckpt.pth`) |
| Stage 1 | ITSDT-15K | `weights/mgmanet_stage1_itsdt_best_ckpt.pth` | 291.7 MB | [GitHub Release](https://github.com/lifhdf/MGMANet/releases/download/v1.0.0/mgmanet_stage1_itsdt_best_ckpt.pth) | Single-frame detector (`MDFI + MSHAF + CSCF`) |

> Note: Since each `.pth` checkpoint exceeds GitHub's 100 MB regular file limit, `*.pth` files are listed in `.gitignore` and distributed via **GitHub Releases**. See [`weights/README.md`](weights/README.md) for SHA256 checksums.

## Acknowledgements

This codebase is built upon [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), [YOLOV](https://github.com/YuHengsss/YOLOV), and [VMamba](https://github.com/MzeroMiko/VMamba). The `CSCF` neck module (`yolox/models/yolo_pafpn.py`) is reused from our team's prior work [SSTFNet](https://doi.org/10.1016/j.infrared.2026.107012).

## License

This project is released under the [MIT License](LICENSE). Third-party components retain their respective original licenses.

## Citation

```bibtex
@article{li2026mgmanet,
  title={MGMANet: Multi-domain Gaussian Multi-scale Attention Network for Multi-frame Infrared Small Target Detection},
  author={Li, Fengqian and Yang, Bo and Guo, Zonghuan and Tie, Yuanhao and Luo, Jun and Pu, Huayan and Pi, Yangjun},
  year={2026}
}

@article{YANG2027107012,
  title={{SSTFNet}: Sparse Spatio-Temporal-Frequency Feature Fusion Network for multi-frame infrared small target detection},
  author={Yang, Bo and Lei, Junbo and Tie, Yuanhao and Kong, Lingchuan and Li, Fengqian and Luo, Jun and Pu, Huayan and Pi, Yangjun},
  journal={Infrared Physics \& Technology},
  volume={161},
  pages={107012},
  year={2027},
  issn={1350-4495},
  doi={10.1016/j.infrared.2026.107012}
}
```
