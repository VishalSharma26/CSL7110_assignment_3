import pandas as pd
import numpy as np
import random

movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")

users = ratings['userId'].unique()
movies_list = ratings['movieId'].unique()

user_map = {u:i for i,u in enumerate(users)}
movie_map = {m:i for i,m in enumerate(movies_list)}

n_users = len(users)
n_movies = len(movies_list)

Q = np.zeros((n_users, n_movies))

alpha = 0.1
gamma = 0.9
epsilon = 0.2

def get_reward(user, movie):
    r = ratings[(ratings['userId']==user) & (ratings['movieId']==movie)]
    if len(r) == 0:
        return 0
    return r['rating'].values[0]


def choose_action(user_idx):

    if random.uniform(0,1) < epsilon:
        return random.randint(0, n_movies-1)
    return np.argmax(Q[user_idx])


episodes = 5000

for _ in range(episodes):

    user = random.choice(users)
    u = user_map[user]

    action = choose_action(u)
    movie = movies_list[action]

    reward = get_reward(user, movie)

    Q[u, action] = Q[u, action] + alpha * (
        reward + gamma * np.max(Q[u]) - Q[u, action]
    )


def recommend(user, n=5):

    u = user_map[user]

    scores = Q[u]

    top_idx = np.argsort(scores)[-n:][::-1]

    print("\nRL Recommendations for User", user, "\n")

    for idx in top_idx:
        movie_id = movies_list[idx]
        title = movies[movies['movieId']==movie_id]['title'].values[0]
        print("Score:", round(scores[idx],3), " Title:", title)


recommend(1)