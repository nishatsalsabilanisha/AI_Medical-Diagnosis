import pandas as pd

df = pd.read_csv("dataset.csv")

# Collect all unique symptoms
symptoms = set()
for col in df.columns[1:]:
    symptoms.update(df[col].dropna().unique())

symptoms = sorted(symptoms)

# Create empty dataframe
new_df = pd.DataFrame(0, index=df.index, columns=symptoms)

# Fill 1 where symptom exists
for i in range(len(df)):
    for col in df.columns[1:]:
        symptom = df.loc[i, col]
        if pd.notna(symptom):
            new_df.loc[i, symptom] = 1

# Add disease column
new_df["Disease"] = df["Disease"]

# Save file
new_df.to_csv("final_dataset.csv", index=False)

print("Dataset conversion DONE ✅")