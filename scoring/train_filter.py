"""
train_filter.py
Trains the Python relevance filter (no AI model involved).

WHAT IT DOES
  About 85% of articles score zero for MAS. Sending them all to Gemma
  wastes the free daily allowance. This filter learns, from the ~9,000
  articles Gemma has already scored, which words tend to appear in
  relevant articles. Then score_articles.py only sends an article to
  Gemma if the filter gives it at least a 15% chance of being relevant
  (or it mentions MAS, inflation, GDP and so on: see MUST_SEND).

HOW (plain terms)
  1. Turn each article (headline + summary) into word counts, weighted so
     rare, telling words count more (this is called TF-IDF).
  2. Fit a logistic regression: it gives each word a score, and adds them
     up into a probability that the article is relevant.
  3. Check it honestly: train on 4/5 of the articles, test on the other 1/5,
     five times over (cross-validation).

Run once now, and again every month or so as more scored articles build up:
  python3 train_filter.py
Saves: relevance_filter.pkl
"""
import csv
import pickle

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

THRESHOLD = 0.15      # send to Gemma if chance of relevance is at least 15%

ARTICLE_FILES = [
    ["news_pool.csv", "ai_scores_pool_gemma4_31b-cloud.csv"],
    ["historical_pool.csv", "ai_scores_history_gemma4_31b-cloud.csv"],
]
FILTER_FILE = "relevance_filter.pkl"

# Articles that mention these always go to Gemma, whatever the filter says.
MUST_SEND = ["MAS ", "Monetary Authority", "inflation", "S$NEER", "Singapore dollar",
             "core CPI", "GDP", "NODX", "wages", "Budget"]


def article_text(headline, summary):
    return (headline + ". " + summary).lower()


def load_training_data():
    texts = []
    labels = []
    importances = []
    for pool_file, score_file in ARTICLE_FILES:
        pool = {}
        with open(pool_file, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                pool[row["id"]] = row
        count = 0
        with open(score_file, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["error"] != "" or row["id"] not in pool:
                    continue
                # skip rows the filter itself wrote (not Gemma's judgement)
                if row["summary"].startswith("Skipped by the Python filter"):
                    continue
                article = pool[row["id"]]
                texts.append(article_text(article["headline"], article["summary"]))
                relevant = 0
                if row["importance"] not in ["", "0"]:
                    relevant = 1
                labels.append(relevant)
                if row["importance"] == "":
                    importances.append(0)
                else:
                    importances.append(int(row["importance"]))
                count = count + 1
        print("  %-24s %5d scored articles" % (pool_file, count))
    return texts, np.array(labels), importances


def main():
    print("Loading articles Gemma has scored...")
    texts, labels, importances = load_training_data()
    print("  total %d, of which %d relevant (%.0f%%)" % (
        len(labels), labels.sum(), labels.mean() * 100))

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                 stop_words="english")
    X = vectorizer.fit_transform(texts)
    model = LogisticRegression(max_iter=3000, C=4, class_weight="balanced")

    # honest check: every article scored by a model that never saw it
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    chance = cross_val_predict(model, X, labels, cv=folds, method="predict_proba")[:, 1]

    print()
    print("CHECK (each article judged by a model that never saw it)")
    important_total = 0
    for value in importances:
        if value >= 4:
            important_total = important_total + 1
    print("threshold  sent to Gemma  relevant caught  important (4+) caught")
    for threshold in [0.05, 0.10, 0.15, 0.20, 0.30]:
        sent = 0
        caught = 0
        important_caught = 0
        for i in range(len(labels)):
            if chance[i] >= threshold:
                sent = sent + 1
                if labels[i] == 1:
                    caught = caught + 1
                if importances[i] >= 4:
                    important_caught = important_caught + 1
        marker = "   <- used" if threshold == THRESHOLD else ""
        print("  %4.2f      %5.0f%%          %5.0f%%           %5.0f%%%s" % (
            threshold, sent * 100.0 / len(labels), caught * 100.0 / labels.sum(),
            important_caught * 100.0 / important_total, marker))

    model.fit(X, labels)
    with open(FILTER_FILE, "wb") as f:
        pickle.dump({"vectorizer": vectorizer, "model": model,
                     "threshold": THRESHOLD, "must_send": MUST_SEND}, f)
    print()
    print("Saved " + FILTER_FILE)

    words = vectorizer.get_feature_names_out()
    order = np.argsort(model.coef_[0])
    top = []
    for k in order[-15:][::-1]:
        top.append(words[k])
    print("Words that most signal relevance: " + ", ".join(top))


main()
