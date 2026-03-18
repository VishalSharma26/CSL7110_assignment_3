import pandas as pd
import numpy as np
from scipy.sparse.linalg import svds
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")

# Prepare Matrix
train, test = train_test_split(ratings, test_size=0.2, random_state=42)
R = train.pivot(index='userId', columns='movieId', values='rating')
user_mean = R.mean(axis=1)
R_centered = R.sub(user_mean, axis=0).fillna(0)

# Apply SVD
k = min(50, min(R_centered.shape)-1)
U, sigma, Vt = svds(R_centered.values, k=k)
sigma = np.diag(sigma)

# Reconstruct Ratings
R_pred = np.dot(np.dot(U, sigma), Vt)
R_pred = pd.DataFrame(R_pred, index=R.index, columns=R.columns)
R_pred = R_pred.add(user_mean, axis=0)
R_pred = R_pred.clip(1, 5)

# Recommendation Function
def recommend(user, n=5):
    user_row = R.loc[user]
    unseen = user_row[user_row.isna()].index
    preds = R_pred.loc[user, unseen]
    top = preds.sort_values(ascending=False)[:n]
    for m, s in top.items():
        title = movies[movies['movieId']==m]['title'].values[0]
        print("Score:", round(s,3), "   Title:", title)

# RMSE
def compute_rmse():
    y_true = []
    y_pred = []
    for _, row in test.iterrows():
        u = row['userId']
        m = row['movieId']
        if u in R_pred.index and m in R_pred.columns:
            y_true.append(row['rating'])
            y_pred.append(R_pred.loc[u, m])
    return np.sqrt(mean_squared_error(y_true, y_pred))

# Precision@K & Recall@K
def precision_recall(user, n=5):
    user_test = test[(test['userId']==user) & (test['rating']>=4)]
    relevant = set(user_test['movieId'])
    user_row = R.loc[user]
    unseen = user_row[user_row.isna()].index
    preds = R_pred.loc[user, unseen]
    top = preds.sort_values(ascending=False)[:n]
    recs = set(top.index)
    hits = len(recs & relevant)
    precision = hits / n
    recall = hits / len(relevant) if len(relevant)>0 else 0
    return precision, recall


print("\nRecommendations for User 1\n")
recommend(1)

print("\nRMSE:", compute_rmse())

p, r = precision_recall(1)
print("\nPrecision@5:", round(p,3))
print("Recall@5:", round(r,3))
