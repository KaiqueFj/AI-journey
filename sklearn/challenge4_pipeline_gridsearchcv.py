from sklearn.datasets import load_wine
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

param_grid = {'svc__C': [0.1, 1, 10, 100, 1000], 'svc__kernel': ['linear', 'rbf']}

X, y = load_wine(return_X_y=True)

x_train, x_test, y_train, y_test = train_test_split(X,y,  test_size=0.2, random_state=42)

pipe = Pipeline([('scaler', StandardScaler()), ('svc', SVC())])


grid = GridSearchCV(pipe, param_grid, cv=5)

grid.fit(x_train, y_train)

print('Best params:', grid.best_params_)
print('Best CV score:', grid.best_score_)

print('Test accuracy:', grid.score(x_test, y_test))


