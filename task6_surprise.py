import pandas as pd
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split, GridSearchCV
from surprise import accuracy

# Load Data
ratings = pd.read_csv("data/ratings.csv")
movies = pd.read_csv("data/movies.csv")

reader = Reader(rating_scale=(1,5))
data = Dataset.load_from_df(ratings[['userId','movieId','rating']], reader)
trainset, testset = train_test_split(data, test_size=0.2)

# Train SVD Model
model = SVD()
model.fit(trainset)
predictions = model.test(testset)
print("RMSE:", accuracy.rmse(predictions))

# Hyperparameter Tuning
param_grid = {
    'n_factors': [20,50],
    'lr_all': [0.002,0.005],
    'reg_all': [0.02,0.1]
}

gs = GridSearchCV(SVD, param_grid, measures=['rmse'], cv=3)

gs.fit(data)

print("Best RMSE:", gs.best_score['rmse'])
print("Best Params:", gs.best_params['rmse'])


# Train Best Model
best_model = gs.best_estimator['rmse']
trainset = data.build_full_trainset()
best_model.fit(trainset)

# Recommend Movies

def recommend(user, n=5):
    all_movies = ratings['movieId'].unique()
    rated = ratings[ratings['userId']==user]['movieId'].values
    unseen = [m for m in all_movies if m not in rated]
    preds = []
    for m in unseen:
        p = best_model.predict(user, m).est
        preds.append((m, p))

    preds = sorted(preds, key=lambda x: x[1], reverse=True)[:n]

    for m, s in preds:
        title = movies[movies['movieId']==m]['title'].values[0]
        print("Score:", round(s,3), "   Title:", title)

from collections import defaultdict

def precision_recall(predictions, k=5, threshold=4):
    user_est_true = defaultdict(list)
    for uid, _, true_r, est, _ in predictions:
        user_est_true[uid].append((est, true_r))
    precisions = {}
    recalls = {}
    for uid, user_ratings in user_est_true.items():
        user_ratings.sort(key=lambda x: x[0], reverse=True)
        top_k = user_ratings[:k]

        relevant = sum((true >= threshold) for (_, true) in user_ratings)
        recommended = sum((est >= threshold) for (est, _) in top_k)
        hit = sum((true >= threshold and est >= threshold) for (est, true) in top_k)

        precisions[uid] = hit / recommended if recommended else 0
        recalls[uid] = hit / relevant if relevant else 0

    return sum(precisions.values())/len(precisions), sum(recalls.values())/len(recalls)



print("\nRecommendations for User 1\n")
recommend(1)

p, r = precision_recall(predictions)
print("\nPrecision@5:", round(p,3))
print("Recall@5:", round(r,3))


