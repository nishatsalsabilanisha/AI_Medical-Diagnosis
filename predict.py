import pickle
import pandas as pd
import numpy as np

# ---------------- LOAD MODELS ----------------
rf_model = pickle.load(open("rf_model.pkl", "rb"))
nb_model = pickle.load(open("nb_model.pkl", "rb"))
le = pickle.load(open("label_encoder.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

# ---------------- LOAD DATA ----------------
df = pd.read_csv("final_dataset.csv")

# ---------------- SUPPORT FILES ----------------
severity_df = pd.read_csv("Symptom-severity.csv")
desc_df = pd.read_csv("symptom_Description.csv")
prec_df = pd.read_csv("symptom_precaution.csv")

severity_dict = dict(zip(severity_df["Symptom"], severity_df["weight"]))
desc_dict = dict(zip(desc_df["Disease"], desc_df["Description"]))

prec_dict = {}
for i in range(len(prec_df)):
    disease = prec_df.iloc[i, 0]
    prec_dict[disease] = prec_df.iloc[i, 1:].dropna().tolist()

# ---------------- RULE-BASED SYSTEM ----------------
rules = {
    "Flu": ["fever", "cough", "headache"],
    "Diabetes": ["frequent_urination", "increased_thirst", "fatigue"],
    "Hypertension": ["headache", "chest_pain", "dizziness"],
    "Migraine": ["headache", "nausea", "sensitivity_to_light"],
}

def rule_based_prediction(symptoms):
    results = []
    for disease, rule_symptoms in rules.items():
        match = len(set(symptoms) & set(rule_symptoms))
        score = match / len(rule_symptoms)

        if score > 0:
            results.append((disease, score))

    return sorted(results, key=lambda x: x[1], reverse=True)


# ---------------- BAYES PROBABILITY ----------------
def bayes_probability(symptoms):
    diseases = df["Disease"].unique()
    probabilities = {}

    for disease in diseases:
        disease_data = df[df["Disease"] == disease]
        prior = len(disease_data) / len(df)

        likelihood = 1
        for symptom in symptoms:
            if symptom in disease_data.columns:
                prob = (disease_data[symptom].sum() + 1) / (len(disease_data) + 2)
                likelihood *= prob

        probabilities[disease] = prior * likelihood

    # Normalize
    total = sum(probabilities.values())
    if total > 0:
        for d in probabilities:
            probabilities[d] /= total

    return sorted(probabilities.items(), key=lambda x: x[1], reverse=True)


# ---------------- BEST-FIRST SEARCH ----------------
def best_first_search(probabilities):
    # probabilities = [(disease, prob), ...]
    # Already sorted → acts like priority queue
    return probabilities[:3]


# ---------------- FEATURE BUILD ----------------
def build_input(symptoms):
    data = [0] * len(columns)
    for s in symptoms:
        if s in columns:
            data[columns.index(s)] = 1
    return data


# ---------------- FINAL PREDICTION ----------------
def predict_disease(symptoms, model_type="rf"):

    input_data = build_input(symptoms)

    model = rf_model if model_type == "rf" else nb_model

    ml_probs = model.predict_proba([input_data])[0]
    ml_probs = ml_probs / np.sum(ml_probs)

    ml_results = []
    for i, prob in enumerate(ml_probs):
        disease = le.inverse_transform([i])[0]
        ml_results.append((disease, prob))

    ml_results = sorted(ml_results, key=lambda x: x[1], reverse=True)

    # ---------------- ADD OTHER AI METHODS ----------------
    bayes_results = bayes_probability(symptoms)
    rule_results = rule_based_prediction(symptoms)

    # ---------------- BEST-FIRST SEARCH ----------------
    final_rank = best_first_search(ml_results)

    # ---------------- FINAL OUTPUT ----------------
    results = []

    for disease, prob in final_rank:
        results.append({
            "disease": disease,
            "probability": round(prob * 100, 2),
            "description": desc_dict.get(disease, "No description"),
            "precautions": prec_dict.get(disease, ["No data"])
        })

    return results