# Medical Image Captioning for Cervical Cancer Screening

> **Research & Educational Project** — Not a clinical diagnostic tool.

This project explores automatic caption generation from cervical colposcopy images using deep learning. It implements and compares six CNN + language model architectures, with the goal of generating structured clinical descriptions from visual input.

---

## Overview

Cervical cancer screening relies heavily on colposcopy examinations, where clinicians visually assess cervical tissue to detect lesions and abnormalities. This project investigates whether image captioning models combining pretrained CNN encoders with LSTM or Transformer language decoders can learn to describe colposcopy images in structured clinical language.

The project is an **academic research experiment**. It does not constitute a clinical tool and has not been validated for clinical use.

---

## Project Motivation

Colposcopy interpretation is a specialized skill. In resource-limited settings, access to experienced clinicians may be limited. This project explores the feasibility of automatic image description generation as a research direction not as a clinical product. The models learn to associate visual features of cervical colposcopy images with structured caption patterns from a labeled dataset.

---

## Dataset

This project uses cervical colposcopy images obtained through the **IARC Cervical Cancer Image Bank** (International Agency for Research on Cancer).

> ⚠️ **The dataset is NOT included in this repository.**
>
> Access to the IARC dataset requires institutional authorization. Redistribution is not permitted. All dataset files (images and metadata) are excluded from this repository in compliance with data access restrictions.

For dataset access, refer to: https://www.iarc.who.int/

See [`data/README.md`](data/README.md) for the required local directory structure.

**Dataset statistics (from executed notebooks):**

| Split | Images | Caption classes |
|-------|--------|----------------|
| Training (raw) | 234 | 16 |
| Training (augmented, target 100/class) | 1,600 | 16 |
| Test | 61 | 16 |

---

## Methodology

The pipeline follows a standard encoder-decoder image captioning architecture:

```
Input Colposcopy Image
        │
        ▼
Image Preprocessing
  • Resize to 224×224
  • ToTensor + ImageNet normalization
        │
        ▼
CNN Encoder (pretrained, frozen)
  • ResNet101  →  (batch, 49, 2048)
  • EfficientNetV2-M  →  (batch, 49, 1280)
  • YOLOv11n backbone  →  (batch, 49, 256)
        │
        ▼
Visual Feature Encoding
  • CNNLSTMEncoder  →  (h, c) LSTM states
  • TransformerEncoderBlock  →  encoded sequence
        │
        ▼
Language Decoder (teacher forcing during training)
  • LSTMDecoder  →  autoregressive caption generation
  • TransformerDecoderBlock  →  masked cross-attention generation
        │
        ▼
Generated Caption
        │
        ▼
Evaluation
  • BLEU-1, BLEU-2, BLEU-3, BLEU-4
  • METEOR
```

**Data Augmentation:**
To address class imbalance (target: 100 samples per caption class), Albumentations is used:
- Rotate ±15° (p=1.0)
- HorizontalFlip (p=1.0)
- VerticalFlip (p=1.0)

---

## Models / Experiments

Six model architectures were implemented and compared:

| # | Encoder | Decoder | CNN Output Dim | Optimizer | Batch | Epochs |
|---|---------|---------|---------------|-----------|-------|--------|
| 1 | **ResNet101** | **LSTM** | 2048 | Adam (1e-5) | 16 | 100 |
| 2 | ResNet101 | Transformer | 2048 | Adam (1e-5) + warmup | 16 | 100 |
| 3 | EfficientNetV2-M | LSTM | 1280 | Adam (1e-5) | 32 | 100 |
| 4 | EfficientNetV2-M | Transformer | 1280 | Adam (1e-5) + warmup | 16 | 100 |
| 5 | YOLOv11n | LSTM | 256 | Adam (1e-4) | 16 | 100 |
| 6 | YOLOv11n | Transformer | 256 | AdamW (1e-5) | 16 | 100 |

> ✅ **Best-performing model: ResNet101 + LSTM** (Model #1)

All CNN backbones are pretrained on ImageNet and frozen during training. Only the projection layers and decoder weights are trained.

---

## Evaluation

All models are evaluated using standard image captioning metrics with `SmoothingFunction().method4` for BLEU scores.

### Results Table

| Model | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR |
|-------|--------|--------|--------|--------|--------|
| **ResNet101 + LSTM** ⭐ | 0.7343 | 0.6762 | 0.6360 | 0.6029 | 0.7603 |
| ResNet101 + Transformer | 0.7006 | 0.6435 | 0.6021 | 0.5652 | 0.7375 |
| EfficientNetV2-M + LSTM | 0.6628 | 0.5938 | 0.5511 | 0.5131 | 0.6979 |
| EfficientNetV2-M + Transformer | 0.6899 | 0.6318 | 0.5919 | 0.5551 | 0.7313 |  				
| YOLOv11n + LSTM | 0.7218 | 0.6587 | 0.6181 | 0.5835 | 0.7532 |				
| YOLOv11n + Transformer | 0.6459 | 0.5648 | 0.5078 | 0.4610 | 0.6879 |

---

## Project Structure

```
medical-image-captioning/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
│
├── configs/
│   └── config.py               ← All hyperparameters and path variables
│
├── data/
│   └── README.md               ← Dataset info and local directory setup
│
├── notebooks/
│   ├── 01_data_exploration.ipynb     ← Dataset EDA and visualizations
│   ├── 02_preprocessing.ipynb        ← Preprocessing and augmentation
│   ├── 03_model_training.ipynb       ← All 6 model experiments
│   └── 04_evaluation.ipynb           ← BLEU/METEOR evaluation
│
├── src/
│   ├── data/
│   │   ├── dataset.py          ← PyTorch Dataset and DataLoader
│   │   ├── preprocessing.py    ← Text cleaning, Vocabulary, transforms
│   │   └── augmentation.py     ← Albumentations augmentation pipeline
│   │
│   ├── models/
│   │   ├── encoder.py          ← ResNet101, EfficientNetV2-M, YOLOv11n encoders
│   │   ├── decoder.py          ← LSTMDecoder, TransformerDecoderBlock
│   │   └── image_captioning.py ← Complete model integration classes
│   │
│   ├── training/
│   │   ├── train.py            ← Training loop, WarmupScheduler, EarlyStopping
│   │   └── losses.py           ← Loss function utilities
│   │
│   └── evaluation/
│       ├── metrics.py          ← BLEU-1/2/3/4 and METEOR computation
│       └── inference.py        ← Caption generation (LSTM and Transformer)
│
└── examples/
    └── example_inference.py    ← CLI demo for ResNet101+LSTM inference
```

---

## Installation

```bash
# Clone the repository
git clone https://github.com/RidwanAkrom/medical-image-captioning.git
cd medical-image-captioning

# Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate         # Linux / macOS
# venv\Scripts\activate          # Windows

# Install dependencies
pip install -r requirements.txt

# Download required NLTK data
python -m nltk.downloader punkt wordnet averaged_perceptron_tagger
```

**YOLO model weights:**
The YOLOv11n classification model (`yolo11n-cls.pt`) is required for YOLO-based experiments.
It can be downloaded automatically by Ultralytics or manually from: https://github.com/ultralytics/ultralytics

---

## Usage

### 1. Configure paths

Edit `configs/config.py` to point to your local dataset:

```python
IMAGES_PATH = "data/raw/Train_Colpo"
CAPTION_FILE = "data/raw/Train_Colpo.xlsx"
```

### 2. Run the notebooks in order

| Notebook | Purpose |
|----------|---------|
| `01_data_exploration.ipynb` | Explore dataset structure and caption distribution |
| `02_preprocessing.ipynb` | Preprocess captions, build vocabulary, run augmentation |
| `03_model_training.ipynb` | Train and compare all 6 model architectures |
| `04_evaluation.ipynb` | Evaluate trained models and compute BLEU/METEOR |

### 3. Run inference (CLI)

```bash
python examples/example_inference.py \
    --image path/to/your/authorized/image.jpg \
    --checkpoint checkpoints/resnet_lstm.pt \
    --vocab checkpoints/vocab.json
```

---

## Limitations

- **Limited dataset size**: The training set contains 234 original images (augmented to 1,600). Performance is bounded by this constraint.
- **Limited caption diversity**: The dataset contains 16 distinct caption classes. The model learns to assign images to one of these patterns rather than generating free-form descriptions.
- **Research-grade evaluation only**: Models were evaluated on a small test set. Results should not be generalized to clinical settings.
- **No clinical validation**: This project has not undergone any clinical validation process. It does not meet requirements for a medical device or diagnostic tool.
- **Augmentation bias**: Geometric augmentation (flip, rotate) may not capture the full variability of real-world colposcopy images.
- **Frozen backbone**: All CNN encoders are frozen during training. Fine-tuning the backbone may improve results.

---

## Disclaimer

> This project is intended for **research and educational purposes only**.
> It is **not** a clinical diagnostic system and must **not** be used for medical decision-making.
> The generated captions are produced by a machine learning model and have not been validated by medical professionals.
> Always consult qualified healthcare professionals for clinical assessments.

---

## Acknowledgements

- Dataset: IARC Cervical Cancer Image Bank (International Agency for Research on Cancer)
- Backbone models: [PyTorch torchvision](https://pytorch.org/vision/) (ResNet101, EfficientNetV2-M), [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (YOLOv11n)
- Augmentation: [Albumentations](https://albumentations.ai/)
- Evaluation: [NLTK](https://www.nltk.org/) (BLEU, METEOR)

---

## Earlier Experiments (Keras)

An earlier version of this project was implemented in TensorFlow/Keras. Those notebooks are preserved locally for reference but are **not included in this repository**. The PyTorch reimplementation is the canonical version.
