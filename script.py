import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier
import seaborn as sns
import joblib

# créer dossiers
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

# générer dataset
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=5,
    weights=[0.8, 0.2],
    random_state=42
)

df = pd.DataFrame(X)
df["target"] = y

df.to_csv("data/dataset.csv", index=False)

# split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# modèle
model = RandomForestClassifier()
model.fit(X_train, y_train)

# prédictions
preds = model.predict(X_test)

# accuracy
acc = accuracy_score(y_test, preds)

# sauvegarder métriques
with open("metrics.txt", "w") as f:
    f.write(f"accuracy: {acc}\n")

# confusion matrix
cm = confusion_matrix(y_test, preds)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("conf_matrix.png")

# sauvegarder modèle
joblib.dump(model, "models/model.joblib")

print("Training finished")
print("Accuracy:", acc)