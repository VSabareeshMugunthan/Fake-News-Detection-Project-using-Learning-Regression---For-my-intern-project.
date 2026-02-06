import joblib

# Load the saved model
loaded_model = joblib.load('fake_news_model.pkl')

print("Model loaded successfully!")

# Example: predict on new text
new_text = """
Your sample news article text goes here...
"""

# Clean it the same way you did during training
cleaned_text = clean_text(new_text)  # use your clean_text function

prediction = loaded_model.predict([cleaned_text])[0]
probability = loaded_model.predict_proba([cleaned_text])[0]

label = "FAKE" if prediction == 1 else "REAL"
conf = probability[1] if prediction == 1 else probability[0]

print(f"Prediction: {label}")
print(f"Confidence: {conf:.1%}")
