# Book Recommender

A simple web-based book recommender built as the final project (AoL) for the Software Engineering course (`COMP6100001`).

## Features
- Search a book title and get up to 10 similar recommendations.
- View book details including author, year, publisher, ISBN, cover image, and average rating.
- User registration and login using Flask-Login and SQLite.
- Save and remove books from a personal favorites list.

## How the Recommendation Works
1. Combines book title and author into a TF-IDF vector (max_features=5000) and selects the top 50 candidates using cosine similarity.
2. Re-ranks those candidates with all-MiniLM-L6-v2 (Sentence-Transformers) embeddings on book titles and returns the top 10 results (excluding the searched book).

## Tech Stack
- **Backend:** Python, Flask, Flask-SQLAlchemy (SQLite), Flask-Login
- **ML / Data:** pandas, numpy, scikit-learn, sentence-transformers, joblib
- **Frontend:** HTML, CSS (Jinja2 templates)

## Project Structure
```text
├── app.py
├── models.py
├── recommender.py
├── templates/
└── .gitignore
