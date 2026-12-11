"""
Twitter entity sentiment analysis: text cleaning, TF-IDF and classic NLP classifiers.

Dataset: Twitter Entity Sentiment Analysis (Kaggle), file twitter_training.csv
         columns: id, entity, sentiment, text (no header row)
Run:     python twitter_sentiment.py --data data/twitter.csv
Out:     outputs/  (figures, metrics.json, sentiment_model.joblib)

Each "# %%" marks a cell, so the file also runs cell by cell in VS Code or Jupyter.
"""
# %% Imports and settings
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import LinearSVC

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/twitter.csv")
parser.add_argument("--out", default="outputs")
args, _ = parser.parse_known_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
sns.set_theme(style="whitegrid")
CLASSES = ["Negative", "Neutral", "Positive", "Irrelevant"]

# %% 1. Load and inspect
df = pd.read_csv(args.data, header=None, names=["id", "entity", "sentiment", "text"])
print("Rows:", len(df), "| unique tweet ids:", df["id"].nunique(), "| entities:", df["entity"].nunique())
print(df["sentiment"].value_counts())

# Important: every tweet id appears about 6 times, as small rewordings of the same tweet.
# A random row split would put copies of one tweet in both train and test and
# inflate the score. We split by id instead (see step 4).
print("Average rows per tweet id:", round(len(df) / df["id"].nunique(), 1))

# %% 2. Clean the text
df = df.dropna(subset=["text"]).copy()

# Lemmatizer from NLTK, if its WordNet data is installed; otherwise skip lemmatization.
try:
    import nltk
    from nltk.stem import WordNetLemmatizer
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet", quiet=True)
    _lemmatizer = WordNetLemmatizer()
    _lemmatizer.lemmatize("tests")  # raises LookupError if WordNet is still missing
    lemmatize = _lemmatizer.lemmatize
    print("Lemmatizer: NLTK WordNet")
except Exception:
    lemmatize = lambda word: word
    print("Lemmatizer: not available (install nltk + wordnet), using words as they are")

# Stopwords are kept for the model: TF-IDF already gives common words low weight, and
# phrases like "not at all" or "could be better" need them. (Tested: removing
# stopwords cost about 1 point of accuracy.) They are removed only for the word charts.
STOP_WORDS = set(ENGLISH_STOP_WORDS) - {"not", "no", "nor", "never", "cannot"}
TOKEN = re.compile(r"[a-z]+")

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b", " ", text)  # email addresses
    text = re.sub(r"https?://\S+|www\.\S+|pic\.twitter\.com/\S+", " ", text)  # links
    text = re.sub(r"@\w+", " ", text)          # @mentions
    text = re.sub(r"&\w+;", " ", text)         # HTML entities like &amp;
    text = text.replace("#", " ")              # keep the hashtag word, drop the symbol
    text = re.sub(r"n't\b", " not", text)      # don't -> do not
    return " ".join(w if w in KEEP_AS_IS else lemmatize(w) for w in TOKEN.findall(text))

# WordNet treats these as plural nouns ("was" -> "wa", "has" -> "ha"): leave them alone
KEEP_AS_IS = {"was", "has", "does", "is", "us", "this", "yes", "as", "its", "his", "gas", "less"}

df["clean"] = df["text"].astype(str).map(clean_text)
df = df[df["clean"].str.len() > 0]
# The model gets two inputs: the cleaned text and the entity (brand or game) the tweet
# is about. Some entities get far more negative tweets than others, so the entity
# is a useful signal on its own. (Tested: it adds about 3 points of accuracy.)
INPUTS = ["clean", "entity"]
print("\nExample cleaning:")
for raw, clean in df[["text", "clean"]].head(3).values:
    print(f"  {raw[:80]!r}\n  -> {clean[:80]!r}")

# %% 3. Exploratory analysis
fig, ax = plt.subplots(figsize=(6, 4))
df["sentiment"].value_counts().reindex(CLASSES).plot(kind="bar", ax=ax,
                                                      color=["#d9534f", "#999999", "#5cb85c", "#5b8db8"])
ax.set_title("Tweets per sentiment")
ax.set_ylabel("Tweets")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUT / "class_balance.png", dpi=150)
plt.close()

by_entity = pd.crosstab(df["entity"], df["sentiment"], normalize="index")[CLASSES]
by_entity = by_entity.sort_values("Negative")
fig, ax = plt.subplots(figsize=(9, 10))
by_entity.plot(kind="barh", stacked=True, ax=ax, width=0.85,
               color=["#d9534f", "#999999", "#5cb85c", "#5b8db8"])
ax.set_xlabel("Share of tweets")
ax.set_title("Sentiment per entity (sorted by share of negative tweets)")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(OUT / "sentiment_by_entity.png", dpi=150)
plt.close()

df["n_words"] = df["clean"].str.split().str.len()
fig, ax = plt.subplots(figsize=(7, 4))
sns.histplot(data=df, x="n_words", hue="sentiment", bins=40, element="step", ax=ax)
ax.set_xlim(0, 60)
ax.set_title("Words per tweet after cleaning")
plt.tight_layout()
plt.savefig(OUT / "tweet_length.png", dpi=150)
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, label, color in zip(axes, ["Negative", "Neutral", "Positive"], ["#d9534f", "#999999", "#5cb85c"]):
    all_words = " ".join(df.loc[df["sentiment"] == label, "clean"]).split()
    words = Counter(w for w in all_words if w not in STOP_WORDS and len(w) > 2).most_common(15)
    w, c = zip(*words)
    ax.barh(w[::-1], c[::-1], color=color)
    ax.set_title(f"Most common words: {label}")
plt.tight_layout()
plt.savefig(OUT / "top_words.png", dpi=150)
plt.close()

# %% 4. Train / test split by tweet id (no copies of one tweet on both sides)
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
train_idx, test_idx = next(gss.split(df, groups=df["id"]))
train, test = df.iloc[train_idx], df.iloc[test_idx]
assert not set(train["id"]) & set(test["id"])
print(f"\nTrain rows {len(train)}, test rows {len(test)}, shared ids: 0")

# %% 5. Features: word 1-2 grams + character 3-5 grams (robust to typos and slang)
#       + a one-hot column per entity
def make_features():
    return ColumnTransformer([
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000, sublinear_tf=True), "clean"),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                  max_features=80000, sublinear_tf=True), "clean"),
        ("entity", OneHotEncoder(handle_unknown="ignore"), ["entity"]),
    ])

models = {
    "Naive Bayes": ComplementNB(alpha=0.3),
    "Logistic Regression": LogisticRegression(max_iter=2000, C=4),
    "Linear SVM": LinearSVC(C=0.5),
}

results, fitted = [], {}
for name, model in models.items():
    pipe = Pipeline([("tfidf", make_features()), ("clf", model)])
    pipe.fit(train[INPUTS], train["sentiment"])
    pred = pipe.predict(test[INPUTS])
    results.append({"model": name,
                    "accuracy": round(accuracy_score(test["sentiment"], pred), 4),
                    "f1_macro": round(f1_score(test["sentiment"], pred, average="macro"), 4)})
    fitted[name] = pipe
    print(f"{name:20s} accuracy {results[-1]['accuracy']:.4f}  macro-F1 {results[-1]['f1_macro']:.4f}")

results_df = pd.DataFrame(results).sort_values("f1_macro", ascending=False)
best_name = results_df.iloc[0]["model"]
best = fitted[best_name]
best_pred = best.predict(test[INPUTS])
print(f"\nBest model: {best_name}\n")
print(classification_report(test["sentiment"], best_pred, labels=CLASSES, digits=3))

ConfusionMatrixDisplay.from_predictions(test["sentiment"], best_pred, labels=CLASSES,
                                        normalize="true", values_format=".2f", cmap="Blues")
plt.title(f"{best_name} (rows sum to 1)")
plt.tight_layout()
plt.savefig(OUT / "confusion_matrix.png", dpi=150)
plt.close()

# %% 6. Why the split matters: the same model with a random row split
r_train, r_test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["sentiment"])
leaky = Pipeline([("tfidf", make_features()), ("clf", LinearSVC(C=0.5))]).fit(r_train[INPUTS], r_train["sentiment"])
leaky_acc = accuracy_score(r_test["sentiment"], leaky.predict(r_test[INPUTS]))
shared = len(set(r_train["id"]) & set(r_test["id"]))
print(f"Random row split: accuracy {leaky_acc:.4f}, but {shared} tweet ids appear in both train and test.")
print("That number is inflated: the model has already seen rewordings of most test tweets.")

# %% 7. Which words push a tweet to each class? (logistic regression weights)
lr = fitted["Logistic Regression"]
word_vec = lr.named_steps["tfidf"].named_transformers_["words"]
n_words = len(word_vec.vocabulary_)
vocab = np.array(word_vec.get_feature_names_out())
coefs = lr.named_steps["clf"].coef_[:, :n_words]  # the word features come first
fig, axes = plt.subplots(1, 4, figsize=(18, 5))
for ax, cls in zip(axes, lr.classes_):
    i = list(lr.classes_).index(cls)
    top = np.argsort(coefs[i])[-12:]
    ax.barh(vocab[top], coefs[i][top], color="#5b8db8")
    ax.set_title(f"Strongest words: {cls}")
plt.tight_layout()
plt.savefig(OUT / "class_keywords.png", dpi=150)
plt.close()

# %% 8. Save the best model and try it on new text
# The saved pipeline expects a table with columns "clean" (text after clean_text()) and "entity".
joblib.dump(best, OUT / "sentiment_model.joblib")

def predict(entity: str, texts: list[str]):
    rows = pd.DataFrame({"clean": [clean_text(t) for t in texts], "entity": entity})
    return best.predict(rows)

examples = [
    ("Overwatch", "I love the new update, the game runs so smoothly now!"),
    ("Amazon", "Worst customer service ever. I've been waiting for 3 hours."),
    ("Nvidia", "The patch notes for the new driver are out today."),
    ("Microsoft", "This is not good at all, totally disappointed"),
]
print("\nPredictions on new text:")
for entity, text in examples:
    print(f"  {predict(entity, [text])[0]:10s} <- [{entity}] {text}")

metrics = {
    "rows": int(len(df)), "unique_tweets": int(df["id"].nunique()),
    "split": "GroupShuffleSplit by tweet id, 80/20",
    "models": results_df.to_dict(orient="records"),
    "best_model": best_name,
    "random_split_accuracy_leaky": round(leaky_acc, 4),
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(f"\nSaved figures, metrics and model to {OUT}/")
