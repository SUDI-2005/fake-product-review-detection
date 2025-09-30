!pip install datasets scikit-learn -q
import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
dataset = load_dataset("debojit01/fake-review-dataset")
# Only split “train” exists
df = dataset["train"].to_pandas()
print("Total examples:", len(df))
df.head()
# Map labels: “CG” = fake = 1, “OR” = real = 0
label_map = {"CG": 1, "OR": 0}

# Drop missing text or label
df = df.dropna(subset=["text_", "label"])

# Create label_id column
df["label_id"] = df["label"].map(label_map)

# (Optional) Shuffle
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
# 80% train, 20% test
df_train, df_test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label_id"])

print("Train size:", len(df_train))
print("Test size:", len(df_test))
X_train = df_train["text_"].tolist()
y_train = df_train["label_id"].values

X_test = df_test["text_"].tolist()
y_test = df_test["label_id"].values
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1,2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train_vec, y_train)
y_pred = model.predict(X_test_vec)
y_prob = model.predict_proba(X_test_vec)[:, 1]

print("=== Classification Report ===")
print(classification_report(y_test, y_pred, digits=4))
print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_prob))
def predict_review(text):
    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0][1]
    label = "FAKE REVIEW ❌" if pred == 1 else "REAL REVIEW ✅"
    print(f"\nReview: {text}")
    print(f"Prediction: {label}")
    print(f"Confidence (fake probability): {prob:.4f}")

while True:
    user_input = input("\nType a review to check (or 'exit' to stop): ")
    if user_input.lower() == "exit":
        print("Exiting prediction loop. Goodbye!")
        break
    predict_review(user_input)
