import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib
import os

os.makedirs('models', exist_ok=True)

data = {
    "text": [
        "Free money now",
        "Win iphone prize",
        "Hello how are you",
        "Call me when free",
        "Congratulations you won lottery",
        "Let's meet tomorrow",
        "Claim your reward now",
        "Are you coming home?"
    ],
    "label": [1,1,0,0,1,0,1,0]
}

df = pd.DataFrame(data)

X = df['text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('clf', MultinomialNB())
])

model.fit(X_train, y_train)

joblib.dump(model, 'models/spam_classifier.pkl')

print("Model trained and saved sucessfully.")