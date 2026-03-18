import pandas as pd
import numpy as np

movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")

movies['genres'] = movies['genres'].str.split('|')

all_genres = set(g for sub in movies['genres'] for g in sub)

for g in all_genres:
    movies[g] = movies['genres'].apply(lambda x: 1 if g in x else 0)


def user_profile(user):
    user_data = ratings[ratings['userId']==user]
    profile = {}
    for _, row in user_data.iterrows():

        m = row['movieId']
        r = row['rating']

        movie_row = movies[movies['movieId']==m]

        for g in all_genres:
            if movie_row[g].values[0] == 1:
                profile[g] = profile.get(g,0) + r

    return profile


def score_movie(user_prof, movie_id):
    movie_row = movies[movies['movieId']==movie_id]
    score = 0
    for g in all_genres:
        if movie_row[g].values[0] == 1:
            score += user_prof.get(g,0)

    return score


def explain(user, movie_id):
    user_prof = user_profile(user)
    movie_row = movies[movies['movieId']==movie_id]
    reasons = []
    for g in all_genres:
        if movie_row[g].values[0] == 1 and g in user_prof:
            reasons.append((g, user_prof[g]))

    reasons = sorted(reasons, key=lambda x: x[1], reverse=True)

    return reasons[:3]


def recommend(user, n=5):
    user_prof = user_profile(user)
    seen = ratings[ratings['userId']==user]['movieId']
    unseen = movies[~movies['movieId'].isin(seen)]
    recs = []
    for _, row in unseen.iterrows():
        m = row['movieId']
        s = score_movie(user_prof, m)
        recs.append((m, s))

    recs = sorted(recs, key=lambda x: x[1], reverse=True)[:n]

    print("\nExplainable Recommendations for User", user, "\n")

    for m, s in recs:
        title = movies[movies['movieId']==m]['title'].values[0]
        reasons = explain(user, m)
        print("Title:", title)
        print("Score:", round(s,2))
        print("Because you like:")

        for g, val in reasons:
            print("-", g)

        print()

def explain_content(movie):
    row = movie_features[movie_features['movieId']==movie]
    if row.empty:
        return []
    row = row.drop(columns=['movieId'])
    features = []

    for col in row.columns:
        if row.iloc[0][col] == 1:
            features.append(col)

    return features

recommend(1)