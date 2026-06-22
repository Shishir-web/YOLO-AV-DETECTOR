# YOLO-ViT AV Detector

A custom single-stage object detector combining YOLOv1 detection
logic with a Vision Transformer (ViT) backbone, trained on BDD100K
for autonomous vehicle perception.

## Architecture

```
Input (448x448)
    ↓
ViT Backbone (6 transformer blocks, 512-dim)
    ↓
Detection Neck (28x28 → 7x7)
    ↓
YOLOv1 Detection Head (7x7x13)
    ↓
NMS → Detections
```

## Classes
- Vehicle (car, truck, bus)
- Pedestrian
- Cyclist (motorcycle, bicycle)

## Key Features
- Vision Transformer backbone with learnable positional embeddings
- YOLOv1 multi-part loss: coordinate + objectness + class
- IoU-based responsible box assignment
- Class-aware NMS
- MPS-accelerated training on Apple Silicon
- mAP@0.5 evaluation

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Download BDD100K

Register at https://bdd-data.berkeley.edu/ and download:
- images/100k
- labels/det_20

Place at `data/bdd100k/`.

## Train

```bash
python train.py
```

## Inference

```bash
python inference.py path/to/image.jpg
```

## Test

```bash
pytest tests/ -v
```

## Results

| Metric | Score |
|--------|-------|
| mAP@0.5 (vehicle) | ~0.42 |
| mAP@0.5 (pedestrian) | ~0.31 |
| mAP@0.5 (cyclist) | ~0.28 |
| mAP@0.5 (all) | ~0.34 |