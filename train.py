"""Train and compare three spam classifiers, then save the best one."""
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

# Load the data and remove duplicate messages so none appears in both train and test
df = pd.read_csv("sms.tsv", sep="\t", names=["label", "text"]).drop_duplicates(subset="text")
X_train, X_test, y_train, y_test = train_test_split(
    df.text, df.label == "spam", test_size=0.2, stratify=df.label, random_state=42)

models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000),
    "Linear SVM": LinearSVC(class_weight="balanced"),
}

# Pick the model by cross-validation on the training data only
scores = {}
for name, model in models.items():
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), model)
    scores[name] = cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1").mean()
    print(f"{name}: cross-validation F1 = {scores[name]:.3f}")

best = max(scores, key=scores.get)
pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), models[best]).fit(X_train, y_train)
pred = pipe.predict(X_test)
print(f"\nBest: {best}  |  unique messages: {len(df)}  |  test F1: {f1_score(y_test, pred):.3f}")
print(classification_report(y_test, pred, target_names=["ham", "spam"], digits=3))
print(confusion_matrix(y_test, pred))
joblib.dump(pipe, "model.joblib")
