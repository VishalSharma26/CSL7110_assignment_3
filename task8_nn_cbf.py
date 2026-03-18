import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")

data = ratings.merge(movies, on="movieId")

genres = movies['genres'].str.get_dummies('|')
genres['movieId'] = movies['movieId']

data = data.merge(genres, on="movieId")

user_avg = ratings.groupby('userId')['rating'].mean().reset_index()
user_avg.columns = ['userId','user_avg']

data = data.merge(user_avg, on='userId')

X = data.drop(columns=['rating','title','genres'])
y = data['rating']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(64, activation='relu'),
    Dense(32, activation='relu'),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')

model.fit(X_train, y_train, epochs=10, batch_size=256, verbose=1)

preds = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, preds))

print("\nNeural Network RMSE:", round(rmse,3))


def recommend(user, n=5):

    user_movies = ratings[ratings['userId']==user]['movieId']

    unseen = movies[~movies['movieId'].isin(user_movies)]

    user_avg_rating = ratings[ratings['userId']==user]['rating'].mean()

    recs = []

    for _, row in unseen.iterrows():

        m = row['movieId']

        features = genres[genres['movieId']==m].drop(columns=['movieId'])

        features['user_avg'] = user_avg_rating

        pred = model.predict(features, verbose=0)[0][0]

        recs.append((m, pred))

    recs = sorted(recs, key=lambda x: x[1], reverse=True)[:n]

    print("\nNN Recommendations for User", user, "\n")

    for m, s in recs:
        title = movies[movies['movieId']==m]['title'].values[0]
        print("Score:", round(s,3), "  Title:", title)


recommend(1)