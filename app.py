
import os
import re
import html
import pickle
import io
from datetime import datetime

import pandas as pd
import nltk
from nltk.corpus import stopwords

from flask import (
    Flask, request, render_template_string,
    redirect, url_for, flash
)

from flask_sqlalchemy import SQLAlchemy

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Database: PostgreSQL if DATABASE_URL is configured,
# otherwise SQLite for immediate local execution.
database_url = os.getenv(
    "DATABASE_URL",
    "sqlite:///" + os.path.join(BASE_DIR, "insightflow.db")
)

if database_url.startswith("postgres://"):
    database_url = database_url.replace(
        "postgres://", "postgresql://", 1
    )

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "insightflow-local-secret")

app.config["SQLALCHEMY_DATABASE_URI"] = database_url
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

# --------------------------------------------------
# DATABASE TABLE
# --------------------------------------------------

class FeedbackRecord(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    text = db.Column(db.Text, nullable=False)
    sentiment = db.Column(db.String(20), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


# --------------------------------------------------
# LOAD TRAINED MODEL AND VECTORIZER
# --------------------------------------------------

MODEL_PATH = os.path.join(BASE_DIR, "models", "sentiment_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(VECTORIZER_PATH, "rb") as f:
    tfidf = pickle.load(f)

# --------------------------------------------------
# RECREATE TRAINING PREPROCESSING
# --------------------------------------------------

try:
    stop_words = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    stop_words = set(stopwords.words("english"))

important_words = {
    "not", "no", "nor", "never",
    "what", "but", "because", "how",
    "why", "very", "too", "only",
    "more", "most"
}

custom_stop_words = stop_words - important_words


def clean_text(text):
    text = str(text)
    text = html.unescape(text)
    text = text.lower()

    # Emoticons
    text = re.sub(r"<3", " love ", text)
    text = re.sub(r":-?d\b", " happy ", text)
    text = re.sub(r":-?\)", " happy ", text)
    text = re.sub(r":-?\(", " sad ", text)
    text = re.sub(r";-?\)", " happy ", text)

    # URLs and mentions
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"@\w+", "", text)

    # Preserve hashtag words
    text = re.sub(r"#", "", text)

    # Expand contractions
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\bcan't\b", "cannot", text)
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"\bi'm\b", "i am", text)
    text = re.sub(r"\bit's\b", "it is", text)
    text = re.sub(r"\bthat's\b", "that is", text)
    text = re.sub(r"\bwhat's\b", "what is", text)
    text = re.sub(r"\byou're\b", "you are", text)
    text = re.sub(r"\bwe're\b", "we are", text)
    text = re.sub(r"\bthey're\b", "they are", text)
    text = re.sub(r"\bi've\b", "i have", text)
    text = re.sub(r"\byou've\b", "you have", text)
    text = re.sub(r"\bi'll\b", "i will", text)

    # Remove punctuation
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Tokenization and stopword removal
    tokens = text.split()
    tokens = [
        word for word in tokens
        if word not in custom_stop_words
    ]

    return " ".join(tokens)


def predict_sentiment(text):
    processed = clean_text(text)

    if not processed:
        raise ValueError("Feedback contains no usable text.")

    vector = tfidf.transform([processed])
    prediction = model.predict(vector)[0]

    return prediction


# --------------------------------------------------
# DASHBOARD HTML
# --------------------------------------------------

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>InsightFlow AI</title>

<style>
* {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
}

body {
    font-family: Arial, sans-serif;
    background: #f3f5fa;
    color: #202a44;
}

header {
    background: #172554;
    color: white;
    padding: 22px 7%;
}

header h1 {
    font-size: 27px;
}

header p {
    margin-top: 7px;
    color: #cbd5e1;
}

.container {
    width: 90%;
    max-width: 1150px;
    margin: 30px auto;
}

.cards {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 15px;
    margin-bottom: 25px;
}

.card, .panel {
    background: white;
    border-radius: 12px;
    padding: 22px;
    box-shadow: 0 3px 12px rgba(0,0,0,.04);
}

.card h3 {
    color: #64748b;
    font-size: 14px;
}

.card h2 {
    margin-top: 12px;
    font-size: 29px;
}

.panel {
    margin-bottom: 22px;
}

.panel h2 {
    margin-bottom: 17px;
    font-size: 20px;
}

textarea {
    width: 100%;
    min-height: 115px;
    padding: 14px;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    resize: vertical;
    font-size: 15px;
}

input[type=file] {
    margin: 12px 0;
}

button {
    background: #2563eb;
    color: white;
    border: none;
    border-radius: 7px;
    padding: 12px 20px;
    cursor: pointer;
    margin-top: 12px;
    font-size: 14px;
}

button:hover {
    background: #1d4ed8;
}

.result {
    margin-top: 18px;
    padding: 16px;
    border-radius: 8px;
    background: #eff6ff;
}

.positive { color: #15803d; font-weight: bold; }
.negative { color: #dc2626; font-weight: bold; }
.neutral { color: #d97706; font-weight: bold; }

.message {
    padding: 12px;
    margin-bottom: 15px;
    background: #e0f2fe;
    border-radius: 7px;
}

.table-wrap {
    overflow-x: auto;
}

table {
    width: 100%;
    border-collapse: collapse;
    min-width: 500px;
}

th, td {
    padding: 12px;
    text-align: left;
    border-bottom: 1px solid #e2e8f0;
    font-size: 14px;
}

th {
    color: #64748b;
    background: #f8fafc;
}

footer {
    text-align: center;
    padding: 25px;
    color: #64748b;
}

@media(max-width: 750px) {
    .cards {
        grid-template-columns: repeat(2, 1fr);
    }

    .container {
        width: 94%;
    }
}

@media(max-width: 420px) {
    .cards {
        grid-template-columns: 1fr;
    }
}
</style>
</head>

<body>

<header>
    <h1>InsightFlow AI</h1>
    <p>Customer Feedback Intelligence and Sentiment Analysis</p>
</header>

<div class="container">

    {% with messages = get_flashed_messages() %}
        {% for message in messages %}
            <div class="message">{{ message }}</div>
        {% endfor %}
    {% endwith %}

    <div class="cards">

        <div class="card">
            <h3>Total Feedback</h3>
            <h2>{{ total }}</h2>
        </div>

        <div class="card">
            <h3>Positive</h3>
            <h2 class="positive">{{ positive }}</h2>
        </div>

        <div class="card">
            <h3>Negative</h3>
            <h2 class="negative">{{ negative }}</h2>
        </div>

        <div class="card">
            <h3>Neutral</h3>
            <h2 class="neutral">{{ neutral }}</h2>
        </div>

    </div>

    <div class="panel">

        <h2>Analyze Customer Feedback</h2>

        <form action="/predict" method="POST">

            <textarea name="feedback"
                placeholder="Enter customer feedback here..."
                required></textarea>

            <button type="submit">Analyze Sentiment</button>

        </form>

        {% if prediction %}

        <div class="result">
            <h3>Prediction Result</h3>
            <p>{{ analyzed_text }}</p>
            <br>
            <h2 class="{{ prediction }}">
                {{ prediction|upper }}
            </h2>
        </div>

        {% endif %}

    </div>

    <div class="panel">

        <h2>Bulk CSV Analysis</h2>

        <p>Upload a CSV file containing a customer feedback text column.</p>

        <form action="/upload" method="POST" enctype="multipart/form-data">

            <input type="file" name="file" accept=".csv" required>

            <br>

            <button type="submit">Upload and Analyze CSV</button>

        </form>

        {% if batch_results %}

        <h3 style="margin-top:25px;">Batch Prediction Results</h3>

        <div class="table-wrap">
        <table>
            <tr>
                <th>Feedback</th>
                <th>Predicted Sentiment</th>
            </tr>

            {% for item in batch_results %}
            <tr>
                <td>{{ item.text }}</td>
                <td class="{{ item.sentiment }}">
                    {{ item.sentiment|upper }}
                </td>
            </tr>
            {% endfor %}
        </table>
        </div>

        {% endif %}

    </div>

    <div class="panel">

        <h2>Recent Prediction History</h2>

        <div class="table-wrap">
        <table>
            <tr>
                <th>Feedback</th>
                <th>Sentiment</th>
                <th>Date</th>
            </tr>

            {% for item in history %}
            <tr>
                <td>{{ item.text[:100] }}</td>
                <td class="{{ item.sentiment }}">
                    {{ item.sentiment|upper }}
                </td>
                <td>{{ item.created_at.strftime('%d-%m-%Y %H:%M') }}</td>
            </tr>
            {% endfor %}

        </table>
        </div>

    </div>

</div>

<footer>
    InsightFlow AI | Machine Learning Powered Customer Feedback Analysis
</footer>

</body>
</html>
"""


# --------------------------------------------------
# SAVE PREDICTIONS TO DATABASE
# --------------------------------------------------

def save_feedback(text, sentiment):
    record = FeedbackRecord(
        text=text,
        sentiment=sentiment
    )

    db.session.add(record)
    db.session.commit()


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

@app.route("/")
def index():

    total = FeedbackRecord.query.count()

    positive = FeedbackRecord.query.filter_by(
        sentiment="positive"
    ).count()

    negative = FeedbackRecord.query.filter_by(
        sentiment="negative"
    ).count()

    neutral = FeedbackRecord.query.filter_by(
        sentiment="neutral"
    ).count()

    history = FeedbackRecord.query.order_by(
        FeedbackRecord.created_at.desc()
    ).limit(20).all()

    return render_template_string(
        HTML,
        total=total,
        positive=positive,
        negative=negative,
        neutral=neutral,
        history=history,
        prediction=None,
        analyzed_text=None,
        batch_results=None
    )


# --------------------------------------------------
# MANUAL PREDICTION
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    text = request.form.get("feedback", "").strip()

    if not text:
        flash("Please enter customer feedback.")
        return redirect(url_for("index"))

    try:
        sentiment = predict_sentiment(text)
        save_feedback(text, sentiment)

        total = FeedbackRecord.query.count()

        positive = FeedbackRecord.query.filter_by(
            sentiment="positive"
        ).count()

        negative = FeedbackRecord.query.filter_by(
            sentiment="negative"
        ).count()

        neutral = FeedbackRecord.query.filter_by(
            sentiment="neutral"
        ).count()

        history = FeedbackRecord.query.order_by(
            FeedbackRecord.created_at.desc()
        ).limit(20).all()

        return render_template_string(
            HTML,
            total=total,
            positive=positive,
            negative=negative,
            neutral=neutral,
            history=history,
            prediction=sentiment,
            analyzed_text=text,
            batch_results=None
        )

    except Exception as e:
        db.session.rollback()
        flash("Prediction error: " + str(e))
        return redirect(url_for("index"))


# --------------------------------------------------
# CSV BULK PREDICTION
# --------------------------------------------------

@app.route("/upload", methods=["POST"])
def upload():

    file = request.files.get("file")

    if not file or not file.filename.lower().endswith(".csv"):
        flash("Please upload a valid CSV file.")
        return redirect(url_for("index"))

    try:
        data = pd.read_csv(file)

        if data.empty:
            raise ValueError("The CSV file is empty.")

        # Find a suitable feedback column
        possible_columns = [
            "text", "feedback", "review",
            "comment", "customer_feedback"
        ]

        column_lookup = {
            str(col).strip().lower(): col
            for col in data.columns
        }

        text_column = next(
            (
                column_lookup[name]
                for name in possible_columns
                if name in column_lookup
            ),
            data.columns[0]
        )

        batch_results = []

        for value in data[text_column].dropna():

            original_text = str(value).strip()

            if not original_text:
                continue

            sentiment = predict_sentiment(original_text)

            save_feedback(original_text, sentiment)

            batch_results.append({
                "text": original_text[:250],
                "sentiment": sentiment
            })

        if not batch_results:
            raise ValueError("No usable feedback records found.")

        flash(
            f"Successfully analyzed {len(batch_results)} feedback records."
        )

        total = FeedbackRecord.query.count()

        positive = FeedbackRecord.query.filter_by(
            sentiment="positive"
        ).count()

        negative = FeedbackRecord.query.filter_by(
            sentiment="negative"
        ).count()

        neutral = FeedbackRecord.query.filter_by(
            sentiment="neutral"
        ).count()

        history = FeedbackRecord.query.order_by(
            FeedbackRecord.created_at.desc()
        ).limit(20).all()

        return render_template_string(
            HTML,
            total=total,
            positive=positive,
            negative=negative,
            neutral=neutral,
            history=history,
            prediction=None,
            analyzed_text=None,
            batch_results=batch_results
        )

    except Exception as e:
        db.session.rollback()
        flash("CSV processing error: " + str(e))
        return redirect(url_for("index"))


# --------------------------------------------------
# START APPLICATION
# --------------------------------------------------

with app.app_context():
    db.create_all()


if __name__ == "__main__":
    app.run(debug=True)
