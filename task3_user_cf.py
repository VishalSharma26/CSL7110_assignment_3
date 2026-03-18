import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")

train, test = train_test_split(ratings, test_size=0.2, random_state=42)

rating_matrix = train.pivot(index='userId', columns='movieId', values='rating')

rating_matrix = rating_matrix.fillna(0)

user_sim = cosine_similarity(rating_matrix)

user_sim = pd.DataFrame(user_sim, index=rating_matrix.index, columns=rating_matrix.index)


def predict_rating(user, movie, k=5):
    sim_users = user_sim[user].sort_values(ascending=False)[1:k+1]
    num = 0
    den = 0
    for u, sim in sim_users.items():
        r = rating_matrix.loc[u, movie] if movie in rating_matrix.columns else 0
        num += sim * r
        den += abs(sim)

    if den == 0:
        return 0

    return num/den


def recommend(user, n=5, k=5):
    user_ratings = rating_matrix.loc[user]
    movies_not_rated = user_ratings[user_ratings==0].index
    preds = []

    for movie in movies_not_rated:
        p = predict_rating(user, movie, k)
        preds.append((movie,p))

    preds = sorted(preds, key=lambda x:x[1], reverse=True)[:n]

    for m,s in preds:
        title = movies[movies['movieId']==m]['title'].values[0]
        print("Score:",round(s,3),"   Title:",title)

def compute_rmse(k=5):
    y_true = []
    y_pred = []
    for _,row in test.iterrows():
        u = row['userId']
        m = row['movieId']
        if u in rating_matrix.index:

            p = predict_rating(u,m,k)

            y_true.append(row['rating'])
            y_pred.append(p)

    return np.sqrt(mean_squared_error(y_true,y_pred))

def precision_recall(user,k=5,n=5):
    user_test = test[(test['userId']==user) & (test['rating']>=4)]
    relevant = set(user_test['movieId'])
    user_ratings = rating_matrix.loc[user]
    movies_not_rated = user_ratings[user_ratings==0].index
    preds = []
    for movie in movies_not_rated:
        p = predict_rating(user,movie,k)
        preds.append((movie,p))

    preds = sorted(preds,key=lambda x:x[1],reverse=True)[:n]

    recs = set([i[0] for i in preds])

    hits = len(recs & relevant)

    precision = hits/n
    recall = hits/len(relevant) if len(relevant)>0 else 0

    return precision,recall


print("\nRecommendations for User 1\n")
recommend(1)

print("\nRMSE:",compute_rmse(5))

p,r = precision_recall(1)
print("\nPrecision@5:",round(p,3))
print("Recall@5:",round(r,3))

for k in [3,5,10]:
    rmse = compute_rmse(k)
    print("\nK =",k," RMSE =",round(rmse,3))
