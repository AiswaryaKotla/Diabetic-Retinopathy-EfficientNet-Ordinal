# Diabetic Retinopathy Multi-Stage Classification  
### EfficientNet-B0 with Ordinal Regression Head | Flask Deployment

This project implements a **multi-stage Diabetic Retinopathy (DR) classification system**
using a **hybrid deep learning architecture combining EfficientNet-B0 and an Ordinal
Regression Head**, deployed as a **Flask web application** for real-time inference.

---

##  Problem Definition

- **Task Type:** Multi-class *ordinal* classification  
- **Objective:** Predict the severity stage of Diabetic Retinopathy from retinal fundus images  
- **Why Ordinal?**  
  DR stages have an inherent order, and ordinal regression helps the model
  learn severity progression more effectively than standard softmax classification.

---

##  DR Stages Considered

| Label | Stage |
|------|------|
| 0 | No Diabetic Retinopathy |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

---

##  Model Architecture

- **Backbone:** EfficientNet-B0 (pretrained on ImageNet)
- **Feature Extraction:** Global Average Pooling
- **Head:** Custom Ordinal Regression Head
- **Loss Function:** Ordinal loss (cumulative link approach)
- **Output:** Ordered probability thresholds mapped to DR stages

This design improves severity-aware predictions and reduces class boundary confusion.

---

##  Dataset

- Retinal fundus images
- Source: *(Kaggle APTOS / EyePACS – specify exact dataset if needed)*
- Dataset is **not included** in the repository due to size constraints.

---

##  Tech Stack

- **Programming Language:** Python  
- **Deep Learning:** TensorFlow / Keras  
- **Architecture:** EfficientNet  
- **Image Processing:** OpenCV, Pillow  
- **Web Framework:** Flask  
- **Frontend:** HTML, CSS  
