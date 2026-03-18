import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = pd.read_csv("data/movies.csv")

movies['genres'] = movies['genres'].str.replace('|',' ',regex=False)

tfidf = TfidfVectorizer(stop_words='english')

tfidf_matrix = tfidf.fit_transform(movies['genres'])

cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

indices = pd.Series(movies.index, index=movies['title']).drop_duplicates()

def recommend(title, n=5):

    idx = indices[title]

    sim_scores = list(enumerate(cosine_sim[idx]))

    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:n+1]

    for i in sim_scores:
        movie = movies.iloc[i[0]]['title']
        score = round(i[1],3)
        print(f"Movie: {movie}    Score: {score}")


print("\nRecommendations for Toy Story (1995)\n")
recommend("Toy Story (1995)")

print("\nRecommendations for Jumanji (1995)\n")
recommend("Jumanji (1995)")