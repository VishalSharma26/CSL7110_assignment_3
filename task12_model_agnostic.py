import pandas as pd
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")

movies['genres'] = movies['genres'].apply(lambda x: x.split('|'))

mlb = MultiLabelBinarizer()
genre_matrix = mlb.fit_transform(movies['genres'])

genre_df = pd.DataFrame(genre_matrix, columns=mlb.classes_)
movie_features = pd.concat([movies[['movieId']], genre_df], axis=1)

data = ratings.merge(movie_features, on='movieId')

X = data.drop(columns=['rating', 'timestamp'])
y = data['rating']

model = Sequential()
model.add(Dense(64, activation='relu', input_dim=X.shape[1]))
model.add(Dense(32, activation='relu'))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mse')
model.fit(X, y, epochs=3, batch_size=256, verbose=0)


def predict(user, movie):
    row = movie_features[movie_features['movieId']==movie]
    if row.empty:
        return 0
    row = row.drop(columns=['movieId'])
    row['userId'] = user

    cols = X.columns
    row = row.reindex(columns=cols, fill_value=0)

    return model.predict(row, verbose=0)[0][0]


def explain(user, movie, top_n=5):
    base = predict(user, movie)
    row = movie_features[movie_features['movieId']==movie].drop(columns=['movieId'])
    row['userId'] = user
    cols = X.columns
    row = row.reindex(columns=cols, fill_value=0)
    impacts = []
    for col in row.columns:
        if col == 'userId':
            continue

        temp = row.copy()
        temp[col] = 0  # remove feature
        new_pred = model.predict(temp, verbose=0)[0][0]
        impact = base - new_pred
        impacts.append((col, impact))
    impacts = sorted(impacts, key=lambda x: abs(x[1]), reverse=True)
    return impacts[:top_n]


def explain_recommendation(user, movie):
    title = movies[movies['movieId']==movie]['title'].values[0]
    score = predict(user, movie)
    print("\nMovie:", title)
    print("Predicted Rating:", round(score,2))
    print("Top influencing features:\n")

    explanations = explain(user, movie)

    for feat, val in explanations:
        if val > 0:
            print(f"+ {feat} increases rating by {round(val,2)}")
        else:
            print(f"- {feat} decreases rating by {round(val,2)}")


# Example
explain_recommendation(1, 1)