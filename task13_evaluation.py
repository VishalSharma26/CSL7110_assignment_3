import pandas as pd
import numpy as np

# assuming you already have these from previous tasks
from task12_model_agnostic import predict, explain
from task10_explainable_cbf import explain_content
from task11_explainable_cf import explain as explain_cf

movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")


# ----------------------------
# 1. Fidelity (Explanation vs Model)
# ----------------------------
def fidelity(user, movie):

    base = predict(user, movie)

    exp = explain(user, movie, top_n=5)

    approx = 0
    for feat, impact in exp:
        approx += impact

    error = abs(base - approx)

    return error


# ----------------------------
# 2. Consistency (similar users)
# ----------------------------
def consistency(user1, user2, movie):

    exp1 = explain(user1, movie)
    exp2 = explain(user2, movie)

    f1 = set([e[0] for e in exp1])
    f2 = set([e[0] for e in exp2])

    overlap = len(f1.intersection(f2))
    total = len(f1.union(f2))

    if total == 0:
        return 0

    return overlap / total


# ----------------------------
# 3. Interpretability (simplicity)
# ----------------------------
def interpretability(user, movie):

    exp = explain(user, movie)

    # fewer features = more interpretable
    return 1 / len(exp)


# ----------------------------
# 4. Compare all methods
# ----------------------------
def evaluate(user, movie):

    title = movies[movies['movieId']==movie]['title'].values[0]

    print("\nEvaluating Explainability for:", title)

    f = fidelity(user, movie)
    c = consistency(user, user+1, movie)
    i = interpretability(user, movie)

    print("\nModel-Agnostic (Task 12)")
    print("Fidelity Error:", round(f,3))
    print("Consistency:", round(c,3))
    print("Interpretability:", round(i,3))

    print("\nContent-Based Explanation (Task 10)")
    cbf = explain_content(movie)
    print("Features:", cbf[:3])

    print("\nNeighborhood-Based CF (Task 11)")
    cf = explain_cf(user, movie)
    print("Top Neighbors:", cf[:3])


# run
evaluate(1, 1)

