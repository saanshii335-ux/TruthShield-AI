import pandas as pd
import pickle

from text_preprocessing import clean_text
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# --------------------------------
# 1. Load datasets
# --------------------------------

fake = pd.read_csv("datasets/Fake.csv")
true = pd.read_csv("datasets/True.csv")

buzz_fake = pd.read_csv("datasets/BuzzFeed_fake_news_content.csv")
buzz_real = pd.read_csv("datasets/BuzzFeed_real_news_content.csv")

politifact_fake = pd.read_csv("datasets/PolitiFact_fake_news_content.csv")
politifact_real = pd.read_csv("datasets/PolitiFact_real_news_content.csv")

# --------------------------------
# 2. Assign labels
# --------------------------------

fake["label"] = 0
true["label"] = 1

buzz_fake["label"] = 0
buzz_real["label"] = 1

politifact_fake["label"] = 0
politifact_real["label"] = 1

# --------------------------------
# 3. Combine datasets
# --------------------------------

datasets = [
    fake[["text", "label"]],
    true[["text", "label"]],
    buzz_fake[["text", "label"]],
    buzz_real[["text", "label"]],
    politifact_fake[["text", "label"]],
    politifact_real[["text", "label"]]
]

df = pd.concat(datasets, ignore_index=True)

df.dropna(subset=["text", "label"], inplace=True)

print("\n========== DATASET DISTRIBUTION ==========")

source_names = [
    "Fake.csv",
    "True.csv",
    "BuzzFeed Fake",
    "BuzzFeed Real",
    "PolitiFact Fake",
    "PolitiFact Real"
]

source_datasets = [
    fake, true, buzz_fake,
    buzz_real, politifact_fake, politifact_real
]

for name, dataset in zip(source_names, source_datasets):
    print(f"{name}: {len(dataset)} articles")

print("\nCombined label distribution:")
print(df["label"].value_counts())

# Remove empty text after preprocessing
df = df[df["text"].str.strip() != ""]

# Remove articles with conflicting labels
conflicts = df.groupby("text")["label"].nunique()
conflicting_texts = conflicts[conflicts > 1].index

df = df[~df["text"].isin(conflicting_texts)]

# Remove remaining duplicates
df.drop_duplicates(subset=["text"], inplace=True)

df.reset_index(drop=True, inplace=True)

print("Samples after conflict removal:", len(df))
print("Remaining conflicting articles:",
      (df.groupby("text")["label"].nunique() > 1).sum())
df["text"] = df["text"].astype(str).apply(clean_text)
# Check articles with conflicting labels
conflicts = df.groupby("text")["label"].nunique()

conflicting_texts = conflicts[conflicts > 1].index

print("\nConflict details:")

for text in conflicting_texts[:10]:
    rows = df[df["text"] == text]

    print("\nText:", repr(text[:200]))
    print("Text length:", len(text))
    print("Labels:", rows["label"].value_counts().to_dict())
    print("Number of records:", len(rows))

conflicting_count = (conflicts > 1).sum()

print("Articles with conflicting labels:", conflicting_count)

df.drop_duplicates(subset=["text"], inplace=True)

df = df[df["text"].str.len() > 20]

print("Total samples:", len(df))
print(df["label"].value_counts())
print("\nLabel percentages:")
print(df["label"].value_counts(normalize=True) * 100)

# --------------------------------
# 4. Features and labels
# --------------------------------

X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# --------------------------------
# 5. TF-IDF
# --------------------------------

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=100000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# --------------------------------
# 6. Machine learning models
# --------------------------------

models = {
    "Naive Bayes": MultinomialNB(),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Linear SVM": CalibratedClassifierCV(
        estimator=LinearSVC(
            class_weight="balanced",
            random_state=42
        ),
        cv=3
    )
}

results = {}

# --------------------------------
# 7. Train and evaluate
# --------------------------------

for name, model in models.items():

    print("\n================================")
    print("Training:", name)
    print("================================")

    model.fit(X_train_vec, y_train)

    predictions = model.predict(X_test_vec)

    accuracy = accuracy_score(y_test, predictions)

    fake_f1 = f1_score(
        y_test,
        predictions,
        pos_label=0
    )

    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    results[name] = {
        "model": model,
        "accuracy": accuracy,
        "fake_f1": fake_f1
    }

# --------------------------------
# 8. Select best model
# --------------------------------

best_name = max(
    results,
    key=lambda name: results[name]["fake_f1"]
)

best_model = results[best_name]["model"]

print("\n================================")
print("BEST MODEL:", best_name)
print("================================")

print(
    "Fake F1-score:",
    round(results[best_name]["fake_f1"], 4)
)

# --------------------------------
# 9. Save improved model
# --------------------------------

with open("model_v2.pkl", "wb") as file:
    pickle.dump(best_model, file)

with open("vectorizer_v2.pkl", "wb") as file:
    pickle.dump(vectorizer, file)

print("\nImproved model saved successfully!")