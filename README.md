# DINO-EFS: Entropy-Guided Edge Intelligence with Efficient Transformer Optimization

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12+-ee4c2c.svg)](https://pytorch.org/)

Official PyTorch implementation of the paper **"DINO-EFS: Entropy-Guided Edge Intelligence with Efficient Transformer Optimization"** by Ankit Kumar, Amit Kumar Behera, Suresh Kumar Gaddi, Maheshkumar H. Kolekar, Rajiv Misra.

## Overview
DINO-EFS is a domain-agnostic, scalable AI framework that integrates self-supervised Vision Transformer (ViT) representations with entropy-guided attention, evolutionary feature selection, and prototype-based classification for efficient data-driven prediction across diverse real-world scenarios.

### Highlights
- **Self-Supervised Vision Transformers:** Leverages DINO/DINOv2 for semantically rich embeddings.
- **Entropy-Guided Attention (EGA):** Enhances discriminative feature localization by suppressing uncertain attention responses.
- **E-CGLEO Feature Selection:** Reduces feature dimensionality by 60–70% while preserving high predictive performance.
- **Edge Deployment:** Knowledge distillation to lightweight student models (e.g., MobileNetV3), combined with structured pruning and INT8 quantization, enables real-time deployment on Raspberry Pi 5 and NVIDIA Jetson Nano.

## Pipeline Architecture
1. **Feature Extraction:** Pre-trained self-supervised DINO/DINOv2 backbones.
2. **Entropy-Guided Attention:** Entropy-based reweighting to focus on confident regions and suppress noise.
3. **Evolutionary Optimization:** E-CGLEO algorithm for offline mask generation to eliminate redundant embedding dimensions.
4. **Prototype-Based Classification:** Learns interpretable class prototypes for final predictions.
5. **Knowledge Distillation & Compression:** Distils the teacher to a lightweight student model, followed by pruning and INT8 quantization for edge deployment.

## Repository Structure
```
DINO_EFS/
│
├── models/
│   ├── dino_efs.py         # Main Teacher Model (DINO + EGA + Prototype Classifier)
│   ├── student.py          # Student Models (MobileNetV3, ShuffleNet, etc.)
│   └── e_cgleo.py          # E-CGLEO Evolutionary Feature Selection
│
├── core/
│   ├── dataset.py          # Dataloaders for PlantVillage, NEU, etc.
│   ├── losses.py           # KD Loss, Soft Target Loss
│   └── utils.py            # Metrics and Helpers
│
├── scripts/
│   ├── train_teacher.py    # Train the DINO-EFS Teacher
│   ├── train_student.py    # Distill knowledge to Student
│   └── export_edge.py      # Pruning, Quantization, and ONNX Export
│
├── baselines/              # Contains legacy CNN baseline codes and results
│
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

## Installation
```bash
git clone https://github.com/ankitkumarece14-ai/DINO_EFS.git
cd DINO_EFS
pip install -r requirements.txt
```

## Usage
### 1. Train the Teacher Model (DINO-EFS)
```bash
python scripts/train_teacher.py --dataset plantvillage --backbone dino_vits16 --epochs 20
```

### 2. Feature Selection (E-CGLEO)
```bash
python scripts/train_teacher.py --apply_ecgleo True --max_iters 50
```

### 3. Train the Student Model (Knowledge Distillation)
```bash
python scripts/train_student.py --teacher_path checkpoints/teacher_best.pth --student mobilenetv3 --epochs 30
```

### 4. Edge Compression & ONNX Export
```bash
python scripts/export_edge.py --model_path checkpoints/student_best.pth --prune_ratio 0.3 --quantize INT8
```

## Datasets
The framework is evaluated on:
1. [PlantVillage](https://data.mendeley.com/datasets/tywbtsjrjv/1) (Agricultural, 39 classes)
2. [NEU Surface Defect Dataset](http://faculty.neu.edu.cn/yunhaidong/NEU-surface-defect-database.html) (Industrial, 6 classes)
3. New Plant Diseases Dataset (Agricultural, 61 classes)

## Citation
If you find this code useful in your research, please consider citing our paper.
