import pandas as pd
import pickle
from sklearn.metrics import accuracy_score, classification_report

# ---------------- LOAD DATA ----------------
df = pd.read_csv("final_dataset.csv")

X = df.drop("Disease", axis=1)
y = df["Disease"]

# ---------------- LOAD ENCODER ----------------
le = pickle.load(open("label_encoder.pkl", "rb"))
y_encoded = le.transform(y)

# ---------------- LOAD MODELS ----------------
rf_model = pickle.load(open("rf_model.pkl", "rb"))
nb_model = pickle.load(open("nb_model.pkl", "rb"))

# ---------------- PREDICTIONS ----------------
rf_pred = rf_model.predict(X)
nb_pred = nb_model.predict(X)

# ---------------- RESULTS ----------------
print("\n🌲 RANDOM FOREST RESULT")
print("Accuracy:", accuracy_score(y_encoded, rf_pred))
print(classification_report(y_encoded, rf_pred))

print("\n🧠 NAIVE BAYES RESULT")
print("Accuracy:", accuracy_score(y_encoded, nb_pred))
print(classification_report(y_encoded, nb_pred))

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import numpy as np

# ---------------- RANDOM FOREST CONFUSION MATRIX ----------------
rf_cm = confusion_matrix(y_encoded, rf_pred)

plt.figure(figsize=(8, 6))
plt.imshow(rf_cm)
plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.tight_layout()
plt.show()

# ---------------- NAIVE BAYES CONFUSION MATRIX ----------------
nb_cm = confusion_matrix(y_encoded, nb_pred)

plt.figure(figsize=(8, 6))
plt.imshow(nb_cm)
plt.title("Naive Bayes Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.tight_layout()
plt.show()