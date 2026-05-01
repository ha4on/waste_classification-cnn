
# CNN-Based Image Classification for Recyclable and Household Waste

> Introduction to AI Programming (01) — Project 1  
> Team: Jiyou Kim / Hyunjun Lim / Yoonjoo Chae  
> Professor: Seunghyun Yoon | Spring 2026  

---

# 📌 Project Goal

This project develops a CNN-based image classification system that classifies waste images into **30 categories** of recyclable and household waste.

Starting from a custom baseline CNN, we systematically improved performance through architectural upgrades and transfer learning, reaching a final mean accuracy of **87%**.

The project demonstrates the **full deep learning workflow**, including:

- dataset preparation
- baseline model design
- model improvement experiments
- performance evaluation
- inference deployment

---

# 📂 Repository Structure

```
Project1/
├── baseline_CNN.py
├── improved_v1.py
├── improved_v2.py
├── improved_v3.py
├── improved_v3_ls.py
├── resnet50.py
├── demo/
│   ├── app.py
│   └── static/
│       └── index.html
├── checkpoints/
├── requirements.txt
└── README.md
```

---

# 📊 Dataset

**Source:**  
Recyclable and Household Waste Classification (Kaggle)

https://www.kaggle.com/datasets/alistairking/recyclable-and-household-waste-classification

**Dataset Summary**

| Item | Value |
|------|------|
| Total Images | 15,000 |
| Classes | 30 |
| Images per Class | 500 |
| Resolution | 256×256 |
| Split | Train 70% / Val 15% / Test 15% |

---

## Download Dataset

```bash
kaggle datasets download alistairking/recyclable-and-household-waste-classification
unzip recyclable-and-household-waste-classification.zip
```

---

## Expected Directory Structure

```
data/Waste/images/images/

├── aerosol_cans/
│   ├── default/
│   └── real_world/

├── aluminum_food_cans/
│   ├── default/
│   └── real_world/

└── ... (30 classes total)
```

---

# ⚙️ Environment & Dependencies

- Python 3.9+
- TensorFlow 2.x
- GPU recommended (Google Colab T4 used)

Install dependencies:

```bash
pip install -r requirements.txt
```

requirements.txt:

```
tensorflow>=2.10.0
scikit-learn>=1.2.0
matplotlib>=3.6.0
numpy>=1.23.0
Pillow>=9.0.0
flask>=2.3.0
```

---

# ⚙️ Configuration

Before running the code, update the dataset path inside each script.

Example:

```python
DATA_ROOT = "data/Waste/images/images"
```

Make sure the dataset path matches your local environment.

---

# 🚀 Training

Each model can be trained by running the corresponding script.

```bash
python baseline_CNN.py
python improved_v1.py
python improved_v2.py
python improved_v3.py
python improved_v3_ls.py
python resnet50.py
```

After training, the following files are automatically saved:

```
checkpoints/<model_name>/

├── best_model.keras
├── learning_curves.png
├── confusion_matrix.png
├── per_class_accuracy.png
```

---

# 📈 Evaluation

Evaluation is performed automatically at the end of training.

Metrics generated:

- Final Test Accuracy
- Classification Report
- Confusion Matrix
- Per-Class Accuracy
- Learning Curves

---

# 🎮 Inference Demo

A web-based inference demo is provided using Flask.

This demo allows real-time image classification using trained models.

---

## Setup

```bash
cd demo
pip install flask tensorflow pillow
```

Place trained model files:

```
demo/checkpoints/

├── baseline/baseline_model.keras
├── improved_v1/best_model.keras
├── improved_v2/best_model.keras
├── improved_v3/best_model.keras
├── improved_v3_ls/best_model.keras
└── resnet50/best_model.keras
```

---

## Run Demo

```bash
python app.py
```

Open browser:

```
http://localhost:3000
```

Upload an image to see predictions.

---

# 📊 Model Performance Summary

| Model | Architecture | Mean Accuracy | Key Feature |
|------|--------------|---------------|-------------|
| Baseline | Custom CNN (3 blocks) | 20% | Flatten, No Augmentation |
| v1 | Custom CNN (4 blocks) | 69% | GAP + Basic Augmentation |
| v2 | EfficientNetB0 | 87% | Transfer Learning |
| v3 | EfficientNetB0 | 86% | Strong Augmentation |
| v4 | EfficientNetB0 | 85% | Label Smoothing |
| v5 | ResNet50 | 87% | Deeper Residual Network |

---

# 🔁 Reproducibility

To ensure consistent results:

- Random seed: **42**
- Optimizer: Adam
- Batch size: 32
- Training platform: Google Colab (T4 GPU)

Training results may slightly vary depending on hardware.

---

# 🔮 Future Improvements

Potential directions for future work:

- Attention-based architectures
- Higher input resolution
- Ensemble learning methods
- Fine-grained classification strategies
