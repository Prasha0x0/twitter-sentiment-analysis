# Twitter Entity Sentiment Analysis

Classify tweets about 32 brands and games (Amazon, Nvidia, FIFA, Fortnite and others) as
**Negative, Neutral, Positive or Irrelevant**. The pipeline covers text cleaning, lemmatization,
TF-IDF features and classic NLP classifiers.

**Data:** [Twitter Entity Sentiment Analysis](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis)
(Kaggle), file `twitter_training.csv`. It has 74,682 rows, but only 12,447 distinct tweets.

## The key finding: the dataset contains near-copies of each tweet

Each tweet appears about **6 times** as small rewordings with the same `id`:

```
2401  Borderlands  Positive  "im getting on borderlands and i will murder you all ,"
2401  Borderlands  Positive  "I am coming to the borders and I will kill you all,"
2401  Borderlands  Positive  "im getting on borderlands and i will kill you all,"
```

A random row split puts rewordings of the same tweet in both training and test, and the model
then appears to score **92%**. Splitting **by tweet id** (`GroupShuffleSplit`) means every test
tweet is new to the model, and the honest accuracy is **57%**. The 92% mostly measures how well
the model remembers tweets it has already seen.

## Results (split by tweet id, 14,704 test rows from 2,487 unseen tweets)

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| **Logistic Regression** | **57.1%** | **0.550** |
| Linear SVM | 56.5% | 0.541 |
| Complement Naive Bayes | 54.4% | 0.512 |
| *Same SVM with a leaky random split* | *92.0%* | – |

Random guessing over the 4 classes scores 25%. Per class, Negative is easiest (F1 0.65), and
Irrelevant is hardest (F1 0.41), because "irrelevant" tweets can sound like any of the other three.

| | |
| --- | --- |
| ![Confusion matrix](outputs/confusion_matrix.png) | ![Sentiment by entity](outputs/sentiment_by_entity.png) |

![Strongest words per class](outputs/class_keywords.png)

## Pipeline

1. **Cleaning:**
   - Lowercase the text.
   - Remove emails, links, @mentions and HTML entities.
   - Keep hashtag words without the `#`.
   - Expand `n't` to `not`.
   - Lemmatize with NLTK WordNet.
2. **Features:**
   - TF-IDF on word 1-2 grams.
   - TF-IDF on character 3-5 grams (robust to typos and slang).
   - A one-hot column for the entity the tweet is about.
3. **Models:** Naive Bayes, Logistic Regression and Linear SVM in scikit-learn pipelines.
4. **Evaluation:** a grouped train/test split, a classification report, a confusion matrix,
   and the words each class relies on most.
5. **Saved model:** `outputs/sentiment_model.joblib`, plus a `predict(entity, texts)` helper.

Two decisions were tested rather than assumed:

| Change | Accuracy |
| --- | --- |
| Baseline (stopwords removed, no entity) | 53.5% |
| + keep stopwords (TF-IDF already down-weights them; "not at all" needs them) | 54.0% |
| + entity as a feature (some brands get far more negative tweets) | **56.5%** |

## Limits and next steps

- The model is bag-of-words, so it misses sarcasm and word order beyond 2-grams. For example,
  it labels the neutral "The patch notes for the new driver are out today" as Positive.
- A fine-tuned transformer such as DistilBERT or Twitter-RoBERTa would be the natural next step,
  evaluated with the same grouped split.

## Run it

```bash
pip install -r requirements.txt
python twitter_sentiment.py --data data/twitter.csv
```

It takes about 3 minutes on a laptop CPU. On the first run NLTK downloads WordNet; without it,
the script skips lemmatization. Figures, `metrics.json` and the model go to `outputs/`.

Note: the tweets contain profanity. In the committed figures, those words are masked
(for example `s***`). The script itself writes the words as they are.

## Licence

The code is under the [0BSD licence](LICENSE). The dataset is not included: download it from
Kaggle, where its own terms apply.
