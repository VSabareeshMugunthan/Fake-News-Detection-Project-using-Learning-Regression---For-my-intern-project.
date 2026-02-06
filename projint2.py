import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# Load and combine (add label: 0=real, 1=fake or vice versa)
true = pd.read_csv('True.csv')
fake = pd.read_csv('Fake.csv')
true['label'] = 0
fake['label'] = 1
df = pd.concat([true, fake], ignore_index=True)

# Optional: use title + text
df['full_text'] = df['title'] + " " + df['text']

X = df['full_text']  # or just 'text'
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Pipeline (super clean)
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=50000, stop_words='english', ngram_range=(1,2))),  # bigrams help a lot
    ('clf', LogisticRegression(max_iter=1000))
])

pipeline.fit(X_train, y_train)
import joblib
joblib.dump(pipeline, 'fake_news_model.pkl')
print("Model saved successfully as 'fake_news_model.pkl'")
y_pred = pipeline.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
while True:
    text = input("\nPaste news text (or 'quit'): ")
    if text.lower() == 'quit':
        break
    pred = pipeline.predict([clean_text(text)])[0]
    prob = pipeline.predict_proba([clean_text(text)])[0][1]
    print("Prediction:", "FAKE" if pred == 1 else "REAL")
    print(f"Confidence: {prob:.1%} fake" if pred == 1 else f"Confidence: {1-prob:.1%} real")
