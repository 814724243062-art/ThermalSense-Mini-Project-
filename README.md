# ThermalSense – Mini Project

**Title:** ThermalSense: Deep Learning-Based Thermal Anomaly Detection for Energy-Efficient Buildings

A student mini-project prototype that accepts a thermal image, preprocesses it, and uses a CNN to estimate whether an unusual thermal pattern may be present.

## Features
- Upload PNG/JPG thermal images.
- Resize image to 64×64 and normalize pixel values.
- CNN binary classifier: `normal` or `anomaly`.
- Display an anomaly score and a screening message.
- Simple Streamlit interface.

## Important limitation
The included dataset generator creates **synthetic thermal-like images only** so that the software pipeline can be tested. It is not real thermal-camera data. Accuracy measured on this synthetic dataset must not be reported as real-world performance. For a valid academic evaluation, replace it with a suitable labelled thermal-image dataset, split by building/session where possible, and report test-set precision, recall, F1-score, confusion matrix and limitations. Do not claim anomaly localization: this version performs image-level classification only.

## Setup (Windows)
1. Install Python 3.11 or 3.12 (recommended for TensorFlow compatibility).
2. Open Command Prompt inside this project folder.
3. Create and activate a virtual environment:

```bash
py -3.11 -m venv .venv
.venv\\Scripts\\activate
```

4. Install packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

5. Create demonstration images:

```bash
python generate_demo_dataset.py
```

6. Train the CNN:

```bash
python train_model.py
```

7. Start the application:

```bash
streamlit run app.py
```

Open the local URL shown in the terminal, usually `http://localhost:8501`.

## Use a real dataset
Place labelled images in:

```text
dataset/
  normal/
    image1.png
  anomaly/
    image2.png
```

Remove the synthetic images before copying a real dataset. Keep class names exactly `normal` and `anomaly`. Ensure you have permission to use the dataset and follow its licence. Thermal images should be collected under documented camera settings and inspection conditions.

## Project structure

```text
ThermalSense-Complete/
├── app.py
├── train_model.py
├── generate_demo_dataset.py
├── requirements.txt
├── README.md
├── dataset/
│   ├── normal/
│   └── anomaly/
└── models/
```

## Suggested evaluation for the final report
- Dataset source, number of images per class, camera and capture conditions.
- Train/validation/test split (avoid near-duplicate images across splits).
- Accuracy, precision, recall, F1-score and confusion matrix on a held-out real test set.
- Compare the CNN with a simple baseline.
- Discuss false positives, false negatives, lighting/material/emissivity effects and camera calibration.

## Disclaimer
This prototype is an educational decision-support demonstration, not a certified building-energy audit or safety inspection tool. A qualified professional should verify any flagged condition.
