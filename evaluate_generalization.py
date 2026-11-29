import pickle
import pandas as pd

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from text_preprocessing import clean_text

# Original six training datasets
training_files = [
    "datasets/Fake.csv",
    "datasets/True.csv",
    "datasets/BuzzFeed_fake_news_content.csv",
    "datasets/BuzzFeed_real_news_content.csv",
    "datasets/PolitiFact_fake_news_content.csv",
    "datasets/PolitiFact_real_news_content.csv"
]

# Load model and vectorizer
model = pickle.load(open("model_v3.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer_v3.pkl", "rb"))

# Collect original training articles
training_texts = set()

for file in training_files:
    data = pd.read_csv(file)

    if "text" not in data.columns:
        print("Skipping:", file)
        continue

    texts = data["text"].dropna().astype(str)
    texts = texts.apply(clean_text)

    training_texts.update(
        text for text in texts if len(text) > 20
    )

print("Unique training articles:", len(training_texts))

# Load WELFake
df = pd.read_csv("datasets/WELFake_Dataset.csv")

df.dropna(subset=["text", "label"], inplace=True)
df["text"] = df["text"].astype(str).apply(clean_text)
df = df[df["text"].str.len() > 20]
df.drop_duplicates(subset=["text"], inplace=True)

print("WELFake articles:", len(df))

# Remove overlapping articles
df = df[~df["text"].isin(training_texts)].copy()

print("Unseen WELFake articles:", len(df))

# Evaluate
X = vectorizer.transform(df["text"])
y = df["label"]
predictions = model.predict(X)

print("\n========== CLEAN WELFAKE EVALUATION ==========")

print("Accuracy:", round(
    accuracy_score(y, predictions) * 100, 2
), "%")

print("\nClassification Report:")
print(classification_report(y, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y, predictions))

print("\nPrediction Distribution:")
print(pd.Series(predictions).value_counts().sort_index())

print("\nActual Label Distribution:")
print(df["label"].value_counts().sort_index())

probabilities = model.predict_proba(X)

print("\nAverage predicted probabilities:")
print("FAKE:", probabilities[:, 0].mean())
print("REAL:", probabilities[:, 1].mean())

print("\nREAL probability statistics:")
print(pd.Series(probabilities[:, 1]).describe())

from sklearn.metrics import accuracy_score, classification_report

print("\n========== THRESHOLD ANALYSIS ==========")

for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:
    predictions_threshold = (
        probabilities[:, 1] >= threshold
    ).astype(int)

    print(f"\nThreshold: {threshold}")

    print("Accuracy:",
          round(accuracy_score(df["label"], predictions_threshold) * 100, 2), "%")

    print(classification_report(
        df["label"],
        predictions_threshold,
        zero_division=0
    ))