# AI Model Integrity & Security Platform

An AI security and assurance platform designed to identify potential integrity issues in machine learning datasets and models, detect distribution shifts, and improve the reliability of AI systems.

**Live Demo:** [https://ai-model-security.vercel.app](https://ai-model-security.vercel.app)

## Project Overview

Machine learning systems can be affected by corrupted training data, unauthorized model modifications, and changes in real-world input distributions.

These issues can reduce model reliability, introduce unexpected predictions, and compromise the integrity of AI applications.

The **AI Model Integrity & Security Platform** aims to address these challenges through three major assessment modules:

1. Training Data Integrity
2. Model Integrity
3. Distribution Shift Detection

The project combines Python-based assessment tools with a web-based interface to make AI security analysis more accessible.

## Key Features

### 1. Training Data Integrity

Evaluates the quality and consistency of image datasets before they are used for model training.

**Capabilities:**
- Detects corrupted or unreadable image files.
- Identifies exact duplicate images using SHA-256 hashing.
- Detects visually similar images using perceptual hashing.
- Analyzes image dimensions and class distribution.
- Supports optional COCO annotation consistency checks.
- Supports YOLO label syntax and bounding-box validation.

**Objective:** Identify dataset-level integrity problems that could affect model training and performance.

### 2. Model Integrity

Compares a trusted reference model against a candidate model to identify potential unauthorized modifications.

**Capabilities:**
- Compares trusted and candidate model files.
- Generates file integrity hashes.
- Evaluates model outputs using fixed probe inputs.
- Measures output differences.
- Checks top-1 prediction agreement.

**Objective:** Identify suspicious changes between a trusted model and a candidate model.

Note: A mismatch is an indication for further investigation, not definitive proof of malicious modification.

### 3. Distribution Shift Detection

Analyzes differences between reference and incoming image datasets to identify potential distribution shifts.

**Capabilities:**
- Compares reference and incoming image datasets.
- Evaluates low-level visual statistics.
- Identifies statistically significant differences.
- Generates a distribution shift assessment score.

**Objective:** Identify changes in incoming data that may affect the reliability of a deployed machine learning model.

---

## System Architecture

The platform consists of two main parts:

**1. Python Assessment Engine**
- Implements dataset integrity checks.
- Performs model integrity comparisons.
- Analyzes distribution shifts.
- Generates structured assessment reports.

**2. Web Application**
- Provides an interactive interface for running assessments.
- Supports dataset uploads and model comparisons.
- Displays assessment results.
- Runs the web-based checks directly in the browser.

### Workflow

1. Provide the required datasets or model files.
2. Select the assessment module.
3. Execute the integrity or distribution analysis.
4. Review the generated results.
5. Investigate any detected anomalies or suspicious differences.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| NumPy | Numerical operations |
| PyTorch | Model integrity assessment |
| TorchScript | Model loading and comparison in Python |
| OpenCV / Image Processing | Image analysis |
| SHA-256 | File integrity checking |
| Perceptual Hashing | Similar-image detection |
| HTML, CSS, JavaScript | Web interface |
| Vercel | Website deployment |
| ONNX | Browser-based model comparison |

---

## Project Structure

```text
AI-Model-Integrity-Security-Platform/
│
├── assurance/
│   └── Python assessment modules
│
├── examples/
│   └── Example inputs and usage
│
├── website/
│   └── Web application
│
├── app.py
│
├── requirements.txt
│
└── README.md
```

---

## Installation and Setup

### Prerequisites

- Python 3.10 or above
- Git
- pip

### 1. Clone the Repository

```bash
git clone https://github.com/rudrasaini47-code/AI-Model-Integrity-Security-Platform.git
```

### 2. Navigate to the Project

```bash
cd AI-Model-Integrity-Security-Platform
```

### 3. Create a Virtual Environment

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For the Python-based model integrity module, install PyTorch if it is not already included:

```bash
pip install torch torchvision
```

### 5. Check Available Commands

```bash
python -m assurance.cli --help
```

---

## Usage Examples

The Python assessment engine provides command-line interfaces for running the different checks.

### Training Data Integrity

```bash
python -m assurance.cli dataset-check \
    --images data/train \
    --out reports/dataset.json
```

### Model Integrity

```bash
python -m assurance.cli model-check \
    --reference trusted.pt \
    --candidate candidate.pt \
    --probes probes.npy \
    --out reports/model.json
```

The current Python implementation supports TorchScript models and requires probe inputs with the appropriate preprocessing.

### Distribution Shift Detection

```bash
python -m assurance.cli shift-check \
    --reference-dir data/reference \
    --incoming-dir data/incoming \
    --out reports/shift.json
```

---

## Live Web Application

The project also provides a deployed web application.

**Access here:** https://ai-model-security.vercel.app

The web interface provides functionality for:
- Training dataset integrity assessment.
- Trusted and candidate model comparison.
- Distribution shift detection.

The browser-based application processes assessment inputs locally in the browser. Uploaded files are not sent to a remote server for these checks, according to the application's current privacy notice.

---

## Testing and Evaluation

The platform can be tested using publicly available datasets and pretrained models.

Suggested datasets:
- CIFAR-10
- Oxford-IIIT Pet Dataset
- COCO Dataset
- VisDrone Dataset

Suggested pretrained models:
- ResNet-18
- MobileNetV3
- YOLO models (for compatible detection experiments)

Testing can involve:
- Introducing duplicate images into a dataset.
- Testing with corrupted image files.
- Comparing original and modified model files.
- Evaluating datasets collected under different lighting or environmental conditions.

---

## Current Limitations

This project is under active development. Some limitations include:

- No universal detection of data poisoning or backdoor attacks.
- Model comparison depends on suitable reference models and probe inputs.
- A model mismatch does not necessarily indicate malicious tampering.
- Distribution shift detection currently focuses on low-level visual statistics rather than full semantic understanding.
- Detection results require human interpretation and further validation.

---

## Future Improvements

Potential extensions include:

- Advanced data poisoning detection.
- Backdoor and trojan detection.
- Semantic embedding-based distribution shift detection.
- Support for additional model formats.
- More comprehensive model behavior analysis.
- Improved visualization and reporting.
- Integration of additional AI security assessment techniques.

---

## Project Goal

The main goal of this project is to develop a practical AI model assurance platform that helps identify potential security and integrity issues throughout the machine learning lifecycle.

By combining training data validation, model integrity assessment, and distribution shift detection, the platform aims to make AI systems more reliable, transparent, and trustworthy.

---

## Author

**Rudra Saini**

GitHub: [@rudrasaini47-code](https://github.com/rudrasaini47-code)

---

*This project is developed for educational and research purposes. Assessment results should be treated as indicators for further investigation rather than definitive security guarantees.*
