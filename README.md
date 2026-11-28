# InsightFlow AI

Customer Feedback Intelligence and Sentiment Analysis System.

## Features
- Customer feedback sentiment prediction
- Positive, Negative and Neutral classification
- CSV bulk prediction
- Prediction history
- Dashboard statistics
- SQL database integration
- TF-IDF and Linear SVM

## Technology Stack
Python, Flask, Pandas, NLTK, Scikit-learn,
TF-IDF, Linear SVM, SQLAlchemy, PostgreSQL, HTML and CSS.

## Installation

1. Create and activate a Python virtual environment.
2. Install dependencies:

   pip install -r requirements.txt

3. Ensure these model files exist:

   models/sentiment_model.pkl
   models/tfidf_vectorizer.pkl

4. Run:

   python app.py

5. Open http://127.0.0.1:5000

## Database

SQLite is used by default.

For PostgreSQL, configure the DATABASE_URL environment variable
with your PostgreSQL connection string before running the application.

## Model Evaluation

Linear SVM:
- Accuracy: 79.37%
- Macro Precision: 73.45%
- Macro Recall: 74.00%
- Macro F1-score: 73.71%

Evaluation performed on a held-out test set of 2,884 records.
