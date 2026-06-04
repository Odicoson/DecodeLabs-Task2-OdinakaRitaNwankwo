import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix,
                              classification_report, f1_score)

# --- Header ---
print("=" * 46)
print("   Iris Flower Classification — KNN Model")
print("=" * 46)

# ----  Load dataset ----
iris = datasets.load_iris()
X = iris.data
y = iris.target

df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = pd.Series(
    iris.target_names[iris.target]
).str.title()

print("\n── First 5 rows ──")
print(df.head())
print(f"\nRows: {df.shape[0]}, Columns: {df.shape[1]}")
print("\n── Species count ──")
print(df['species'].value_counts())

# --- Split data ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples:  {len(X_test)}")

# ---- Feature scaling ----
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)
print("Feature scaling complete!")

# ---- Train KNN model ----
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)
print("Model trained successfully!")

# ---- Evaluate ----
y_pred   = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
f1       = f1_score(y_test, y_pred, average='weighted')

print(f"\nAccuracy: {accuracy * 100:.2f}%")
print(f"F1 Score: {f1 * 100:.2f}%")
print("\n--- Classification Report ---")
print(classification_report(
    y_test, y_pred,
    target_names=iris.target_names
))

# ---- Sample predictions --
print("--- Sample Predictions (first 5 test flowers) ---")
for i in range(5):
    actual    = iris.target_names[y_test[i]]
    predicted = iris.target_names[y_pred[i]]
    status    = "✓ Correct" if actual == predicted else "✗ Wrong"
    print(f"  Flower {i+1}: Actual = {actual:12} | Predicted = {predicted:12} | {status}")

# ---- Live prediction ----
print("\n── Try Your Own Flower Measurements ──")
print("Enter 4 measurements to predict the species.")
try:
    sl = float(input("Sepal length (cm) e.g. 5.1: "))
    sw = float(input("Sepal width  (cm) e.g. 3.5: "))
    pl = float(input("Petal length (cm) e.g. 1.4: "))
    pw = float(input("Petal width  (cm) e.g. 0.2: "))

    custom = np.array([[sl, sw, pl, pw]])
    custom_scaled = scaler.transform(custom)
    prediction = model.predict(custom_scaled)
    print(f"\n🌸 Predicted Species: {iris.target_names[prediction[0]].title()}")
except ValueError:
    print("Invalid input — please enter numbers only.")

# --- Confusion matrix chart ----
plt.style.use('dark_background')
cm  = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(6, 4))
ax.imshow(cm, cmap='Greens')
ax.set_xticks(range(3))
ax.set_yticks(range(3))
ax.set_xticklabels(iris.target_names, rotation=45)
ax.set_yticklabels(iris.target_names)
ax.set_xlabel('Predicted')
ax.set_ylabel('Actual')
ax.set_title('Confusion Matrix — Iris KNN Classifier')
for i in range(3):
    for j in range(3):
        text_color = 'white' if i == j else 'black'
        ax.text(j, i, cm[i, j],
                ha='center', va='center',
                fontsize=14, color=text_color,
                fontweight='bold')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150,
            bbox_inches='tight')   # saves image for GitHub
plt.show()

print("\nConfusion matrix saved as confusion_matrix.png")
print("=" * 50)