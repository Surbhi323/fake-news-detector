# ---- Importing libraries ----
import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# ---- Loading data ----
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")


# ---- Adding labels ----
fake["label"] = 0   # fake
true["label"] = 1   # real


# ---- Merging both datasets ----
data = pd.concat([fake, true])

# shuffle data
data = data.sample(frac=1).reset_index(drop=True)


# ---- Keeping only needed columns ----
data = data[["text", "label"]]


# ---- Cleaning text ----
def clean_text(t):
    t = t.lower()
    t = re.sub(r'[^a-zA-Z]', ' ', t)
    t = re.sub(r'\s+', ' ', t)
    return t

data["text"] = data["text"].apply(clean_text)


# ---- Splitting data ----
x = data["text"]
y = data["label"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)


# ---- Converting text to numbers ----
tfidf = TfidfVectorizer(max_features=5000)

x_train = tfidf.fit_transform(x_train)
x_test = tfidf.transform(x_test)


# ---- Training model ----
model = LogisticRegression()
model.fit(x_train, y_train)


# ---- Checking accuracy ----
y_pred = model.predict(x_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))


# ---- Function to test new news ----
def check_news(news):
    news = clean_text(news)
    vec = tfidf.transform([news])
    pred = model.predict(vec)

    if pred[0] == 0:
        return "Fake News"
    else:
        return "Real News"


# ---- Testing with example ----
sample = "Government announces new policy today"
print("\nSample:", sample)
print("Prediction:", check_news(sample))