import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load Dataset
movies = pd.read_csv("archive (5)/tmdb_5000_movies.csv")

# Select Required Columns
movies = movies[['title','genres','overview']]

# Handle Missing Values
movies.fillna('', inplace=True)

# Combine Features
movies['content'] = movies['genres'] + " " + movies['overview']

# Convert Text into Numbers
vectorizer = TfidfVectorizer(stop_words='english')

feature_vectors = vectorizer.fit_transform(
    movies['content']
)

# Similarity Matrix
similarity = cosine_similarity(
    feature_vectors
)

def recommend(movie_name):

    movie_name = movie_name.lower()

    movie_titles = movies['title'].str.lower()

    if movie_name not in movie_titles.values:
        print("Movie Not Found")
        return

    index = movie_titles[
        movie_titles == movie_name
    ].index[0]

    similarity_scores = list(
        enumerate(similarity[index])
    )

    sorted_movies = sorted(
        similarity_scores,
        key=lambda x:x[1],
        reverse=True
    )

    print("\nRecommended Movies:\n")

    count = 1

    for movie in sorted_movies[1:6]:

        movie_index = movie[0]

        print(
            count,
            ".",
            movies.iloc[movie_index]['title']
        )

        count += 1

movie = input("Enter Movie Name: ")

recommend(movie)