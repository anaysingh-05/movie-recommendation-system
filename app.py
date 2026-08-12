import streamlit as st
import pandas as pd
import ast

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@st.cache_data
def load_data():

    movies = pd.read_csv("dataset/tmdb_5000_movies.csv")
    credits = pd.read_csv("dataset/tmdb_5000_credits.csv")

    movies = movies.merge(credits, on="title")

    movies = movies[
        ['movie_id', 'title', 'overview',
         'genres', 'keywords', 'cast', 'crew']
    ]

    movies.dropna(inplace=True)

    def convert(obj):
        L = []

        for i in ast.literal_eval(obj):
            L.append(i['name'])

        return L

    movies['genres'] = movies['genres'].apply(convert)
    movies['keywords'] = movies['keywords'].apply(convert)

    def convert3(obj):
        L = []
        counter = 0

        for i in ast.literal_eval(obj):

            if counter != 3:
                L.append(i['name'])
                counter += 1
            else:
                break

        return L

    movies['cast'] = movies['cast'].apply(convert3)

    def fetch_director(obj):
        L = []

        for i in ast.literal_eval(obj):

            if i['job'] == 'Director':
                L.append(i['name'])
                break

        return L

    movies['crew'] = movies['crew'].apply(fetch_director)

    movies['tags'] = (
        movies['overview'] +
        movies['genres'].apply(lambda x: ' '.join(x)) +
        movies['keywords'].apply(lambda x: ' '.join(x)) +
        movies['cast'].apply(lambda x: ' '.join(x)) +
        movies['crew'].apply(lambda x: ' '.join(x))
    )

    return movies


@st.cache_resource
def create_similarity(movies):

    cv = CountVectorizer(
        max_features=5000,
        stop_words='english'
    )

    vectors = cv.fit_transform(movies['tags']).toarray()

    similarity = cosine_similarity(vectors)

    return similarity


movies = load_data()
similarity = create_similarity(movies)


def recommend(movie):

    matches = movies[
        movies['title'].str.lower() == movie.lower()
    ]

    if matches.empty:
        return []

    movie_index = matches.index[0]

    distances = similarity[movie_index]

    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommendations = []

    for i in movie_list:
        recommendations.append(
            movies.iloc[i[0]].title
        )

    return recommendations


st.title("🎬 Movie Recommendation System")

st.write(
    "Enter a movie name and get 5 similar movie recommendations."
)

movie_name = st.text_input("Enter a movie name:")


if st.button("Recommend Movies"):

    if movie_name:

        recommendations = recommend(movie_name)

        if recommendations:

            st.subheader("Recommended Movies:")

            for movie in recommendations:
                st.write("🎥", movie)

        else:

            st.error(
                "Movie not found. Please check the movie name."
            )

    else:

        st.warning("Please enter a movie name.")