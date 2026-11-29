import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from text_preprocessing import clean_text


RANDOM_STATE = 42

# --------------------------------
# 1. Load original datasets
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
# 3. Load new dataset
# --------------------------------

new_data = pd.read_csv("datasets/RealFakeNews_clean.csv")

new_data["label"] = new_data["label"].map({
    "FAKE": 0,
    "REAL": 1
})

# --------------------------------
# 4. Combine datasets
# --------------------------------

datasets = [
    fake[["text", "label"]],
    true[["text", "label"]],
    buzz_fake[["text", "label"]],
    buzz_real[["text", "label"]],
    politifact_fake[["text", "label"]],
    politifact_real[["text", "label"]],
    new_data[["text", "label"]]
]

df = pd.concat(datasets, ignore_index=True)

print("Combined dataset shape:", df.shape)
print("\nLabel distribution:")
print(df["label"].value_counts())

# --------------------------------
# 5. Clean text
# --------------------------------

df.dropna(subset=["text", "label"], inplace=True)

df["text"] = df["text"].apply(clean_text)

df = df[df["text"].str.len() > 20]

# Remove conflicting labels
conflicts = df.groupby("text")["label"].nunique()

conflicting_texts = conflicts[conflicts > 1].index

print("\nConflicting articles:", len(conflicting_texts))

df = df[~df["text"].isin(conflicting_texts)]

# Remove duplicates
df.drop_duplicates(subset="text", inplace=True)

df.reset_index(drop=True, inplace=True)

print("\n========== CLEAN DATASET ==========")
print("Total articles:", len(df))
print("\nFinal label distribution:")
print(df["label"].value_counts())

print("\nLabel percentages:")
print(df["label"].value_counts(normalize=True) * 100)

# --------------------------------
# 6. Train-test split
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["label"],
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=df["label"]
)

# --------------------------------
# 7. TF-IDF vectorization
# --------------------------------

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=100000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# --------------------------------
# 8. Train Linear SVM
# --------------------------------

print("\nTraining Experimental Linear SVM...")

base_model = LinearSVC(
    class_weight="balanced",
    random_state=RANDOM_STATE
)

model = CalibratedClassifierCV(
    estimator=base_model,
    cv=3
)

model.fit(X_train_tfidf, y_train)

# --------------------------------
# 9. Evaluate model
# --------------------------------

predictions = model.predict(X_test_tfidf)

print("\n========== MODEL V3 RESULTS ==========")

print(
    "Accuracy:",
    round(accuracy_score(y_test, predictions) * 100, 2),
    "%"
)

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# --------------------------------
# 10. Save experimental model
# --------------------------------

with open("model_v3.pkl", "wb") as file:
    pickle.dump(model, file)

with open("vectorizer_v3.pkl", "wb") as file:
    pickle.dump(vectorizer, file)

print("\nExperimental model V3 saved successfully!")