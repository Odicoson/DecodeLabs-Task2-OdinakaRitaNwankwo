# Project 2: Data Classification Using AI 🌸
### DecodeLabs Industrial Training Kit | Batch 2026

---

## 📌 Overview
This project builds a **K-Nearest Neighbors (KNN) classification model** that learns to identify iris flower species from physical measurements. It demonstrates the full supervised learning pipeline — from raw data to live predictions.

---

## 🎯 Goal
Train a machine learning model that can look at 4 flower measurements and correctly classify which of 3 iris species the flower belongs to.

---

## ✅ Key Requirements Met
- ✔️ Loaded and explored the Iris dataset (150 samples)
- ✔️ Split data into 80% training and 20% testing sets
- ✔️ Applied feature scaling using StandardScaler
- ✔️ Trained a KNN classification model (k=5)
- ✔️ Evaluated with Accuracy Score, F1 Score, and Classification Report
- ✔️ Visualised results using a Confusion Matrix

---

## 🧠 Key Skills Demonstrated
| Skill | How It Was Applied |
|---|---|
| Data Handling | Loaded Iris dataset, built DataFrame, explored shape and class distribution |
| Supervised Learning | Trained KNN model on labelled flower data |
| Feature Scaling | Used StandardScaler to normalise measurements before training |
| Model Training | Used `model.fit()` with training data |
| Model Evaluation | Accuracy, F1 Score, Classification Report, Confusion Matrix |
| Live Prediction | User can input custom measurements and get a real-time species prediction |

---

## 📊 Dataset — The Iris Benchmark
| Property | Value |
|---|---|
| Total Samples | 150 rows |
| Classes | 3 (Setosa, Versicolor, Virginica) |
| Features | 4 (Sepal Length, Sepal Width, Petal Length, Petal Width) |
| Balance | 50 samples per class (perfectly balanced) |

---

## 🏗️ Project Pipeline (IPO Model)
```
INPUT                  PROCESS                  OUTPUT
──────────────────────────────────────────────────────
Iris Dataset     →     Train-Test Split    →    Accuracy Score
Feature Scaling  →     KNN Algorithm       →    F1 Score
                                           →    Confusion Matrix
                                           →    Live Prediction
```

---

## 🔬 Algorithm — K-Nearest Neighbors (KNN)
KNN classifies a new data point by finding the **K most similar examples** it has already seen and taking a majority vote.

```
New flower measurements
         ↓
Find 5 nearest neighbours in training data
         ↓
Majority vote → predicted species
```

- **k = 5** neighbours used
- **Euclidean distance** used to measure similarity
- **Feature scaling** applied first so no measurement dominates unfairly

---

## 📈 Results
| Metric | Score |
|---|---|
| Accuracy | 100.00% |
| F1 Score (weighted) | 100.00% |
| Training Samples | 120 |
| Testing Samples | 30 |

### Confusion Matrix
![Confusion Matrix](confusion_matrix.png)

All 30 test flowers were correctly classified — 0 errors across all 3 species.

---

## 🛠️ Tools & Libraries
| Tool | Purpose |
|---|---|
| Python 3.x | Programming language |
| pandas | Dataset loading and exploration |
| scikit-learn | KNN model, StandardScaler, metrics |
| matplotlib | Confusion matrix visualisation |
| numpy | Custom prediction input handling |

---

## ▶️ How to Run

**1. Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/DecodeLabs-AI-Projects.git
cd DecodeLabs-AI-Projects/Project2
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the classifier**
```bash
python classifier.py
```

**4. Try the live prediction**
When prompted, enter 4 flower measurements:
```
Sepal length (cm): 5.1
Sepal width  (cm): 3.5
Petal length (cm): 1.4
Petal width  (cm): 0.2
→ Predicted Species: Setosa 🌸
```

---

## 📁 File Structure
```
Project2/
├── classifier.py          # Main classification script
├── confusion_matrix.png   # Auto-generated confusion matrix chart
└── README.md              # This file
```

---

## 💡 Key Learnings
- **Why we split data:** Training and testing on the same data would be like giving a student the exam answers before the test — it proves nothing. The 30 test flowers were never shown to the model during training.
- **Why we scale features:** Without StandardScaler, measurements in larger units would unfairly dominate the KNN distance calculation.
- **Why F1 Score matters:** Accuracy alone can be misleading on imbalanced datasets. F1 Score gives a more complete picture of model performance.

---

## Intern
Odinaka R. Nwankwo
