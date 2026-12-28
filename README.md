# AI Model Integrity & Security Platform — v0.2

This revised starter contains **only the three requested assessment modules**:

1. Training Data Integrity
2. Model Integrity
3. Distribution Shift Detection

Inference provenance / cryptographic signing is intentionally excluded from this version.

## Setup

Python 3.10+ recommended. From this directory:

```bash
python -m venv venv
# macOS/Linux
source venv/bin/activate
# Windows
venv\Scripts\activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The CLI and the dataset/shift modules do not import PyTorch. Install PyTorch for the model-check command:

```bash
python -m pip install torch torchvision
```

Check commands:

```bash
python -m assurance.cli --help
```

## Module 1 — Training Data Integrity

Checks:
- unreadable/corrupt image files
- exact duplicate images (SHA-256)
- visually similar images (perceptual hash)
- image dimensions and class-folder counts
- optional COCO annotation consistency
- optional YOLO label syntax and normalized bounding-box ranges

Example:

```bash
python -m assurance.cli dataset-check --images data/train --out reports/dataset.json
```

COCO:

```bash
python -m assurance.cli dataset-check --images data/images --coco-json data/annotations.json --out reports/coco.json
```

YOLO:

```bash
python -m assurance.cli dataset-check --images data/images --yolo-labels data/labels/train --yolo-classes data/classes.txt --out reports/yolo.json
```

Expected layout for class-folder counts:

```text
data/train/
  cat/
    001.jpg
  dog/
    002.jpg
```

For COCO/YOLO, provide the annotation file/folder separately. This starter does not automatically reconcile every image path in annotation files to the image directory.

## Module 2 — Model Integrity

This starter compares a candidate TorchScript model against a trusted reference model on the same fixed probe tensor. It reports file hashes, output difference and top-1 agreement.

Prepare `probes.npy` with shape `[N,C,H,W]`, dtype float32, using the exact preprocessing expected by the model.

```bash
python -m assurance.cli model-check --reference trusted.pt --candidate candidate.pt --probes probes.npy --out reports/model.json
```

The current implementation supports TorchScript (`torch.jit.save` / `torch.jit.load`), not arbitrary `.pth` checkpoints or ONNX yet.

A mismatch is a review signal, not proof of malicious substitution. A backdoor may remain dormant if the probe set does not contain its trigger.

## Module 3 — Distribution Shift Detection

Compares low-level visual statistics between two image folders.

```bash
python -m assurance.cli shift-check --reference-dir data/reference --incoming-dir data/incoming --out reports/shift.json
```

Supported image formats: JPG, JPEG, PNG, BMP, TIF, TIFF, WEBP.

The reported score is the fraction of six tested features with statistically significant differences. It is not a probability of attack. Changes can be caused by season, terrain, sensor, illumination or compression.

## Suggested test models and datasets

- Start with torchvision pretrained ResNet-18 or MobileNetV3 for classification experiments.
- For detection later, use Ultralytics YOLO models and a compatible dataset.
- Public dataset sources: CIFAR-10, Oxford-IIIT Pet, COCO and VisDrone. Check each dataset/model licence and terms before redistribution or commercial use.

TorchVision pretrained weights are not automatically TorchScript files. To use this module, export a model to TorchScript and ensure the probe tensor preprocessing matches the model.

## Limitations / next improvements

- No general semantic label validation or poisoning attribution.
- No universal backdoor detector; controlled trigger experiments can be added later.
- No ONNX adapter yet.
- No semantic embedding-based shift detection yet.
- Perceptual duplicate grouping is a simple greedy method and may be slow on very large datasets.
- No graphical dashboard yet; reports are JSON so the analysis core can be tested independently.
