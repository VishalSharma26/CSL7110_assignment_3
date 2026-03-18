import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")

R = ratings.pivot(index='userId', columns='movieId', values='rating').fillna(0)

user_sim = cosine_similarity(R)
user_sim = pd.DataFrame(user_sim, index=R.index, columns=R.index)


def get_neighbors(user, k=5):
    sims = user_sim[user].sort_values(ascending=False)
    return sims.iloc[1:k+1]


def predict(user, movie, k=5):
    neighbors = get_neighbors(user, k)
    num = 0
    den = 0
    for neigh, sim in neighbors.items():

        r = R.loc[neigh, movie]

        if r > 0:
            num += sim * r
            den += abs(sim)

    if den == 0:
        return 0

    return num / den


def explain(user, movie, k=5):
    neighbors = get_neighbors(user, k)
    reasons = []
    for neigh, sim in neighbors.items():
        r = R.loc[neigh, movie]
        if r > 0:
            reasons.append((neigh, sim, r))
    reasons = sorted(reasons, key=lambda x: x[1], reverse=True)
    return reasons[:3]


def recommend(user, n=5):
    seen = ratings[ratings['userId']==user]['movieId']
    unseen = [m for m in R.columns if m not in seen.values]
    recs = []
    for m in unseen:
        s = predict(user, m)
        recs.append((m, s))
    recs = sorted(recs, key=lambda x: x[1], reverse=True)[:n]
    print("\nExplainable CF Recommendations for User", user, "\n")

    for m, s in recs:
        title = movies[movies['movieId']==m]['title'].values[0]
        reasons = explain(user, m)
        print("Title:", title)
        print("Score:", round(s,3))
        print("Because similar users liked it:")
        for neigh, sim, r in reasons:
            print(f"- User {neigh} (sim={round(sim,2)}) rated {r}")

        print()


recommend(1)