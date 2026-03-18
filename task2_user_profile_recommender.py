import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")

movies['genres'] = movies['genres'].str.replace('|',' ',regex=False)

tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies['genres'])

movie_index = pd.Series(movies.index, index=movies['movieId'])

def build_user_profile(user_id):

    user_ratings = ratings[ratings['userId'] == user_id]

    profile = np.zeros(tfidf_matrix.shape[1])
    total_rating = 0

    for _, row in user_ratings.iterrows():

        idx = movie_index[row['movieId']]
        rating = row['rating']

        profile += rating * tfidf_matrix[idx].toarray().flatten()
        total_rating += rating

    profile = profile / total_rating

    return profile.reshape(1,-1)


def recommend_for_user(user_id, n=5):

    profile = build_user_profile(user_id)

    sim = cosine_similarity(profile, tfidf_matrix)

    sim_scores = list(enumerate(sim[0]))

    watched = ratings[ratings['userId']==user_id]['movieId']
    watched_idx = movie_index[watched].values

    sim_scores = [s for s in sim_scores if s[0] not in watched_idx]

    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[:n]

    for i in sim_scores:
        title = movies.iloc[i[0]]['title']
        score = round(i[1],3)
        print(f"Score: {score}    Title: {title}")

def recommend_list(user_id, n=5):

    profile = build_user_profile(user_id)

    sim = cosine_similarity(profile, tfidf_matrix)

    sim_scores = list(enumerate(sim[0]))

    watched = ratings[ratings['userId']==user_id]['movieId']
    watched_idx = movie_index[watched].values

    sim_scores = [s for s in sim_scores if s[0] not in watched_idx]

    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[:n]

    return [i[0] for i in sim_scores]

def precision_at_k(user_id, k=5):

    recs = recommend_list(user_id, k)

    relevant = ratings[(ratings['userId']==user_id) & (ratings['rating']>=4.5)]

    relevant_idx = movie_index[relevant['movieId']].values

    hits = len(set(recs) & set(relevant_idx))

    return hits / k

def recall_at_k(user_id, k=5):

    recs = recommend_list(user_id, k)

    relevant = ratings[(ratings['userId']==user_id) & (ratings['rating']>=4.5)]

    relevant_idx = movie_index[relevant['movieId']].values

    hits = len(set(recs) & set(relevant_idx))

    return hits / len(relevant_idx)

def main():
    print("\nRecommendations for User 1\n")
    recommend_for_user(1)

    print("\nRecommendations for User 5\n")
    recommend_for_user(5)

    user = 1

    p = precision_at_k(user,5)
    r = recall_at_k(user,5)

    print("\nEvaluation for User", user)
    print("Precision@5:", round(p,3))
    print("Recall@5:", round(r,3))

if __name__ == '__main__':
    main()
