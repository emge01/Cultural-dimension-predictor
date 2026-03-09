import sys
print("Python executable:", sys.executable)
print("Sys.path:", sys.path)
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    TrainingArguments,
    Trainer
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import joblib

# Load both datasets
df1 = pd.read_csv("/Users/beth_mia/Documents/Hofstede_Cultural_analysis_2.0/Data/bert_training_data_Hofstede.csv")
df2 = pd.read_csv("/Users/beth_mia/Documents/Hofstede_Cultural_analysis_2.0/Data/training_dataset_meyer.csv")

# Merge them
df = pd.concat([df1, df2], ignore_index=True)

# Drop rows without labels
df = df.dropna(subset=["label"])

# Encode labels
label_encoder = LabelEncoder()
encoded_labels = label_encoder.fit_transform(df["label"].values)

label_names = label_encoder.classes_.tolist()
label_encoder_path = "label_encoder.pkl"
joblib.dump(label_encoder, label_encoder_path)

print("Classes:", label_names)
print("Types:", [type(x) for x in label_names])

# Texts
texts = df["text"].tolist()

# Train/validation split
train_texts, val_texts, train_labels, val_labels = train_test_split(
    texts, encoded_labels, test_size=0.2, random_state=42
)

# Tokenization
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=512)
val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=512)


# Dataset class
class CulturalDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item

    def __len__(self):
        return len(self.labels)


train_dataset = CulturalDataset(train_encodings, train_labels)
val_dataset = CulturalDataset(val_encodings, val_labels)

model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=len(label_names)
)

# Training arguments
training_args = TrainingArguments(
    output_dir="results",
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_dir="./logs",
    logging_steps=10,
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    learning_rate=2e-5,
    weight_decay=0.01
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset
)

# Train
trainer.train()

# Evaluate
outputs = trainer.predict(val_dataset)
predictions = outputs.predictions.argmax(axis=1)

# Classification report
print("\nClassification Report:\n")
print(classification_report(val_labels, predictions, target_names=label_names, zero_division=0))

# Save model & tokenizer
model.save_pretrained("./")
tokenizer.save_pretrained("./")
