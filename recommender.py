import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os
import joblib

# def load_model():
#     if all([
#         os.path.exists('tfidf_vectorizer.joblib'),
#         os.path.exists('tfidf_matrix.joblib'),
#         os.path.exists('bert_embeddings.npy'),
#         os.path.exists('books_df.pkl')
#     ]):
#         tfidf_vectorizer = joblib.load('tfidf_vectorizer.joblib')
#         tfidf_matrix = joblib.load('tfidf_matrix.joblib')
#         bert_embeddings = np.load('bert_embeddings.npy', allow_pickle=True)
#         books_df_loaded = pd.read_pickle('books_df.pkl')
#         print("All models and data loaded successfully.")
#         return tfidf_vectorizer, tfidf_matrix, bert_embeddings, books_df_loaded
#     else:
#         print("Some model files are missing. Please save the models first.")
#         return None, None, None, None

# tfidf_vectorizer, tfidf_matrix, bert_embeddings, books_df = load_model()

# Load data
books_df = pd.read_csv('Books.csv')
ratings_df = pd.read_csv('Ratings.csv')

# Bersihkan kolom string
books_df['Book-Title'] = books_df['Book-Title'].astype(str).str.strip()
books_df['Book-Author'] = books_df['Book-Author'].astype(str).str.strip()

# Combine title + author untuk TF-IDF
books_df['title_author'] = books_df['Book-Title'] + " " + books_df['Book-Author']

# TF-IDF vectorizer dan matrix
tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
tfidf_matrix = tfidf_vectorizer.fit_transform(books_df['title_author'])

# Index mapping title lowercase -> index dataframe
indices = pd.Series(books_df.index, index=books_df['Book-Title'].str.lower()).drop_duplicates()

# Load BERT model (sentence-transformers)
bert_model = SentenceTransformer('all-MiniLM-L6-v2')

# Precompute BERT embeddings untuk semua buku judul
book_titles = books_df['Book-Title'].tolist()
bert_embeddings = bert_model.encode(book_titles, convert_to_tensor=False, show_progress_bar=True)

def hybrid_recommendations(title, top_n=10, tfidf_candidates=50):
    title = title.strip()
    if not title:
        return []

    title_lower = title.lower()

    if title_lower not in indices:
        return []  # judul tidak ditemukan

    idx = books_df[books_df['Book-Title'].str.lower() == title_lower].index

    if len(idx) == 0:
        return []

    query_text = books_df.loc[idx[0], 'title_author']
    query_tfidf = tfidf_vectorizer.transform([query_text])

    # TF-IDF filtering tahap 1: ambil top tfidf_candidates teratas dari cosine similarity TF-IDF
    cosine_sim_tfidf = cosine_similarity(query_tfidf, tfidf_matrix).flatten()
    candidate_indices = cosine_sim_tfidf.argsort()[::-1][:tfidf_candidates]

    # Prepare kandidat untuk BERT re-ranking
    candidate_indices_list = candidate_indices.tolist()

    # Encode query judul dengan BERT
    query_embedding = bert_model.encode([title], convert_to_tensor=False)

    # Ambil embeddings kandidat
    candidate_embeddings = [bert_embeddings[i] for i in candidate_indices_list]

    # Hitung similarity BERT (cosine)
    bert_similarities = cosine_similarity(query_embedding, candidate_embeddings).flatten()

    # Sort kandidat berdasarkan BERT similarity
    sorted_bert_indices = np.argsort(bert_similarities)[::-1]

    recommended_books = []
    for i in sorted_bert_indices:
        book_idx = candidate_indices_list[i]
        book_title = books_df.at[book_idx, 'Book-Title']
        if book_title.lower() == title_lower:
            continue  # skip input judul yang sama
        book_author = books_df.at[book_idx, 'Book-Author']
        recommended_books.append({
            'title': book_title,
            'author_name': book_author
        })
        if len(recommended_books) >= top_n:
            break

    return recommended_books

def get_book_details(identifier, by_isbn=False):
    if by_isbn:
        match = books_df[books_df['ISBN'] == identifier.strip()]
    else:
        title_lower = identifier.lower().strip()
        match = books_df[books_df['Book-Title'].str.lower() == title_lower]
        
    if match.empty:
        return None
    
    book = match.iloc[0].to_dict()
    isbn = book['ISBN']
    book_ratings = ratings_df[ratings_df['ISBN'] == isbn]
    if not book_ratings.empty:
        book['avg_rating'] = round(book_ratings['Book-Rating'].mean(), 2)
        book['num_ratings'] = len(book_ratings)
    else:
        book['avg_rating'] = None
        book['num_ratings'] = 0
    return book

def save_model(tfidf_vectorizer, tfidf_matrix, bert_embeddings, books_df):
    if not os.path.exists('tfidf_vectorizer.joblib'):
        joblib.dump(tfidf_vectorizer, 'tfidf_vectorizer.joblib')
        print("TF-IDF vectorizer saved.")
    else:
        print("TF-IDF vectorizer already exists. Skip saving.")

    if not os.path.exists('tfidf_matrix.joblib'):
        joblib.dump(tfidf_matrix, 'tfidf_matrix.joblib')
        print("TF-IDF matrix saved.")
    else:
        print("TF-IDF matrix already exists. Skip saving.")

    if not os.path.exists('bert_embeddings.npy'):
        np.save('bert_embeddings.npy', bert_embeddings)
        print("BERT embeddings saved.")
    else:
        print("BERT embeddings already exists. Skip saving.")

    if not os.path.exists('books_df.pkl'):
        books_df.to_pickle('books_df.pkl')
        print("Books DataFrame saved.")
    else:
        print("Books DataFrame already exists. Skip saving.")

# # # Contoh penggunaan:

# Setelah fit dan encode, simpan model:
save_model(tfidf_vectorizer, tfidf_matrix, bert_embeddings, books_df)

# # # Ketika mau load model dari file:
# if tfidf_vectorizer is not None:
# # #     # lanjut pakai model
