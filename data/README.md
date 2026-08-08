# Data Directory

This directory is intentionally **empty in the repository**.

The IARC Cervical Cancer Image Bank dataset used in this project is **not included** due to data access and redistribution restrictions.

---

## Dataset

| Item | Detail |
|------|--------|
| **Name** | IARC Cervical Cancer Image Bank |
| **Source** | International Agency for Research on Cancer (IARC) |
| **Access** | Restricted — requires institutional authorization |
| **Official link** | https://www.iarc.who.int/ |

---

## Why the Dataset Is Excluded

The IARC dataset contains clinical medical images collected under controlled research conditions. Redistribution is not permitted without explicit authorization from IARC. The images also carry implicit privacy considerations, as they originate from clinical screening programs.

Do **not** upload the dataset or its metadata to any public repository.

---

## Dataset Statistics (informational only)

These numbers are taken from the executed notebooks and are included here for reference only. No actual data files are provided.

| Split | Images | Caption classes |
|-------|--------|----------------|
| Training (raw) | 234 | 16 |
| Training (augmented) | 1,600 | 16 |
| Test | 61 | 16 |

---

## Required Local Directory Structure

To run this project locally, obtain authorized access to the IARC dataset and organize it as follows:

```
data/
├── raw/
│   ├── Train_Colpo/           ← original training images (.jpg)
│   ├── Train_Colpo.xlsx       ← training captions (image, caption columns)
│   ├── Test_Colpo/            ← original test images (.jpg)
│   └── Test_Colpo.xlsx        ← test captions
│
└── processed/
    ├── Train_Augmented_Colpo/         ← augmented images (auto-generated)
    └── Train_Augmented_Colpo.xlsx     ← augmented captions (auto-generated)
```

The `processed/` directory is created automatically when you run the augmentation pipeline in `notebooks/02_preprocessing.ipynb` or via `src/data/augmentation.py`.

---

## How to Obtain the Dataset

1. Visit the [IARC website](https://www.iarc.who.int/) and follow their procedures for research data access requests.
2. Once authorized, organize the images into the directory structure above.
3. Update the path variables in `configs/config.py` if your local paths differ.

---

> **Privacy Notice**: Do not include any patient-identifiable information in this repository. The `.gitignore` file excludes all `.xlsx` files and `data/raw/` and `data/processed/` directories.
