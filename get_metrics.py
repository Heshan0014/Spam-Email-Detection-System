import pandas as pd
import pickle
import numpy as np
from pathlib import Path
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load dataset
df = pd.read_csv('Enron_Txt_fn.csv')

# Clean data
def clean_email(text):
    text = str(text).lower()
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['email_cleaned'] = df['email'].apply(clean_email)
df['email'] = df['email'].fillna("").astype(str)

# TF-IDF Vectorization
tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
X = tfidf.fit_transform(df['email_cleaned'])
y = df['label']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Load the saved model
model = pickle.load(open('spam_classifier.pkl', 'rb'))

# Get predictions
y_pred = model.predict(X_test)

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("=== MODEL PERFORMANCE METRICS ===")
print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
print(f"Recall:    {recall:.4f} ({recall*100:.2f}%)")
print(f"F1-Score:  {f1:.4f}")
print(f"\nModel Type: {type(model).__name__}")
print(f"Test Set Size: {len(y_test)} emails")
print(f"Training Set Size: {len(y_train)} emails")
