import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier

X,y = load_iris(return_X_y=True)

for k in [1,5,15,30]:
    print(f'K-Neighbors: {k} ->')
    scores = cross_val_score(KNeighborsClassifier(n_neighbors=k), X, y, cv=5)


    print(f'Mean score: {scores.mean()}')
    print(f'Std. dev.: {scores.std()}')


