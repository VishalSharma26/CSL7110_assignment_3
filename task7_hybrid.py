import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")

movies['genres'] = movies['genres'].str.replace('|',' ')

from sklearn.feature_extraction.text import CountVectorizer
from scipy.sparse.linalg import svds

R = ratings.pivot(index='userId', columns='movieId', values='rating')

user_mean = R.mean(axis=1)

R_centered = R.sub(user_mean, axis=0).fillna(0)

k = min(50, min(R_centered.shape)-1)

U, sigma, Vt = svds(R_centered.values, k=k)

sigma = np.diag(sigma)

R_pred = np.dot(np.dot(U, sigma), Vt)

R_pred = pd.DataFrame(R_pred, index=R.index, columns=R.columns)

R_pred = R_pred.add(user_mean, axis=0)

R_pred = R_pred.clip(1,5)
cv = CountVectorizer()
genre_matrix = cv.fit_transform(movies['genres'])

cbf_sim = cosine_similarity(genre_matrix)

cbf_sim = pd.DataFrame(cbf_sim, index=movies['movieId'], columns=movies['movieId'])

def cbf_predict(user, movie):

    user_movies = ratings[ratings['userId']==user]

    sims = cbf_sim[movie].loc[user_movies['movieId']]

    weighted = sims.values * user_movies['rating'].values

    if sims.sum() == 0:
        return 0

    return weighted.sum() / sims.sum()

def cf_predict(user, movie):

    if user in R_pred.index and movie in R_pred.columns:
        return R_pred.loc[user, movie]

    return 0

def hybrid_score(user, movie, alpha=0.5):

    cbf = cbf_predict(user, movie)
    cf = cf_predict(user, movie)

    return alpha*cbf + (1-alpha)*cf

def recommend(user, n=5):

    all_movies = movies['movieId']

    rated = ratings[ratings['userId']==user]['movieId']

    unseen = [m for m in all_movies if m not in rated.values]

    preds = []

    for m in unseen:
        score = hybrid_score(user, m, 0.5)
        preds.append((m, score))

    preds = sorted(preds, key=lambda x: x[1], reverse=True)[:n]

    for m, s in preds:
        title = movies[movies['movieId']==m]['title'].values[0]
        print("Score:", round(s,3), "  Title:", title)


print("\nHybrid Recommendations for User 1\n")
recommend(1)

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

data = []

for _, row in ratings.sample(5000).iterrows():

    u = row['userId']
    m = row['movieId']
    r = row['rating']

    cbf = cbf_predict(u, m)
    cf = cf_predict(u, m)

    movie_pop = ratings[ratings['movieId']==m]['rating'].mean()
    user_avg = ratings[ratings['userId']==u]['rating'].mean()

    data.append([cbf, cf, movie_pop, user_avg, r])

df = pd.DataFrame(data, columns=['cbf','cf','pop','user_avg','rating'])

X = df[['cbf','cf','pop','user_avg']]
y = df['rating']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

def meta_predict(user, movie):

    cbf = cbf_predict(user, movie)
    cf = cf_predict(user, movie)

    movie_pop = ratings[ratings['movieId']==movie]['rating'].mean()
    user_avg = ratings[ratings['userId']==user]['rating'].mean()

    X = pd.DataFrame([[cbf, cf, movie_pop, user_avg]],
                     columns=['cbf','cf','pop','user_avg'])

    return model.predict(X)[0]

from sklearn.metrics import mean_squared_error

def compute_rmse():

    y_true = []
    y_pred = []

    for _, row in ratings.sample(2000).iterrows():

        u = row['userId']
        m = row['movieId']

        p = meta_predict(u, m)

        y_true.append(row['rating'])
        y_pred.append(p)

    return np.sqrt(mean_squared_error(y_true, y_pred))


print("\nHybrid RMSE:", compute_rmse())