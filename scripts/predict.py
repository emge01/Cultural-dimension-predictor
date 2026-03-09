import os
import pandas as pd
import torch
import joblib
from transformers import BertTokenizer, BertForSequenceClassification
from torch.utils.data import DataLoader, TensorDataset

# === 1. Load dataset ===
df = pd.read_csv(
    "/Users/beth_mia/Documents/Hofstede_Cultural_analysis_2.0/Data/Dread_clean.csv",
    usecols=[1]
)
texts = df.iloc[:, 0].astype(str).tolist()

# === 2. Load model and tokenizer ===
model_path = "/Users/beth_mia/Documents/Hofstede_Cultural_analysis_2.0/Models"
tokenizer = BertTokenizer.from_pretrained(model_path)
model = BertForSequenceClassification.from_pretrained(model_path)
model.eval()

# === 3. Load label encoder ===
mlb = joblib.load(os.path.join(model_path, "label_encoder.pkl"))
label_names = mlb.classes_

# === 4. Dimension groups ===
dimension_groups = {
    # Hofstede
    "Power Distance": ["High Power Distance", "Low Power Distance"],
    "Individualism vs Collectivism": ["Individualism", "Collectivism"],
    "Masculinity vs Femininity": ["Masculinity", "Femininity"],
    "Uncertainty Avoidance": ["High Uncertainty Avoidance", "Low Uncertainty Avoidance"],
    "Long-Term Orientation": ["Long-Term Orientation", "Short-Term Orientation"],
    "Indulgence vs Restraint": ["Indulgence", "Restraint"],

    # Meyer’s 8 dimensions
    "Communicating": ["Low-Context", "High-Context"],
    "Evaluating": ["Direct Negative Feedback", "Indirect Negative Feedback"],
    "Persuading": ["Principles-First", "Applications-First"],
    "Leading": ["Egalitarian", "Hierarchical"],
    "Deciding": ["Consensual", "Top-Down"],
    "Trusting": ["Task-Based", "Relationship-Based"],
    "Disagreeing": ["Confrontational", "Avoids Confrontation"],
    "Scheduling": ["Linear-Time", "Flexible-Time"]
}

# === 5. Tokenize input ===
encodings = tokenizer(
    texts,
    padding=True,
    truncation=True,
    max_length=512,
    return_tensors="pt"
)
dataset = TensorDataset(encodings['input_ids'], encodings['attention_mask'])
loader = DataLoader(dataset, batch_size=8)

# === 6. Predict ===
all_probs = []
with torch.no_grad():
    for i, batch in enumerate(loader):
        input_ids, attention_mask = batch
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.sigmoid(outputs.logits).cpu().numpy()
        all_probs.extend(probs)

        # Live batch progress
        print(f"Processed batch {i+1}/{len(loader)} ({min((i+1)*loader.batch_size, len(texts))}/{len(texts)} texts)", end="\r")
print("\n✅ Prediction complete.\n")

# === 7. Keep dominant pole per dimension and prepare results ===
dominant_results = []
prob_matrix = []

for i, (text, probs) in enumerate(zip(texts, all_probs), start=1):
    label_scores = {label: float(score) for label, score in zip(label_names, probs)}

    # dominant pole per dimension (>=0.5)
    dominant_labels = {}
    for dim, poles in dimension_groups.items():
        pole_scores = {pole: label_scores.get(pole, 0.0) for pole in poles}
        if pole_scores:
            best_pole = max(pole_scores, key=pole_scores.get)
            best_score = pole_scores[best_pole]
            if best_score >= 0.5:
                dominant_labels[dim] = {"label": best_pole, "score": best_score}

    # Text-level progress
    print(f"\nText {i}/{len(texts)}:")
    print(text)
    print("Predicted dominant labels:")
    for dim, info in dominant_labels.items():
        print(f"  {dim}: {info['label']} (score: {info['score']:.2f})")

    dominant_results.append({
        "text": text,
        "predicted_labels": dominant_labels
    })

    # full probability matrix row
    row_probs = {"text": text}
    row_probs.update(label_scores)
    prob_matrix.append(row_probs)

# === 8. Save dominant poles CSV (readable) ===
flattened_results = []
for res in dominant_results:
    flat_row = {"text": res["text"]}
    for dim in dimension_groups.keys():  # iterate over ALL dimensions
        if dim in res["predicted_labels"]:
            info = res["predicted_labels"][dim]
            flat_row[f"{dim}_label"] = info["label"]
            flat_row[f"{dim}_score"] = info["score"]
        else:
            flat_row[f"{dim}_label"] = None
            flat_row[f"{dim}_score"] = None
    flattened_results.append(flat_row)


os.makedirs("results", exist_ok=True)
pd.DataFrame(flattened_results).to_csv("results/dread_cultural.csv", index=False)

# === 9. Save full probability matrix CSV ===
pd.DataFrame(prob_matrix).to_csv("results/dread_culture_probabilities.csv", index=False)

print("\n✅ Readable dominant poles CSV saved as 'results/dread_cultural.csv'")
print("✅ Full label probability CSV saved as 'results/dread_culture_probabilities.csv'")
