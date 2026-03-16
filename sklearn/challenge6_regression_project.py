# Models : linear regression, ridge ( regularization + linear), randon forest regressor

from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import (GridSearchCV, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

param_grid  = {'model__n_estimators': [100,200], 'model__max_depth': [None,10,20]}

X,y = fetch_california_housing(return_X_y=True)

x_train, x_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)


pipe_lr = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LinearRegression())
])

pipe_ridge = Pipeline([
    ('scaler', StandardScaler()),
    ('model', Ridge())
])

pipe_rf = Pipeline([
    ('scaler', StandardScaler()),
    ('model', RandomForestRegressor())
])

scores_lr = cross_val_score(scoring='neg_root_mean_squared_error', estimator=pipe_lr, X=x_train, y=y_train, cv=5)
print('Linear Regression')
print(f'RMSE: {-scores_lr.mean():.3f}')
print(f'Std:  {scores_lr.std():.3f}') 

scores_ridge = cross_val_score(scoring='neg_root_mean_squared_error', estimator=pipe_ridge, X=x_train, y=y_train, cv=5)
print('Ridge Regression')
print(f'RMSE: {-scores_ridge.mean():.3f}')
print(f'Std:  {scores_ridge.std():.3f}') 

scores_rf = cross_val_score(scoring='neg_root_mean_squared_error', estimator=pipe_rf, X=x_train, y=y_train, cv=5)
print('Random Forest Regression')
print(f'RMSE: {-scores_rf.mean():.3f}')
print(f'Std:  {scores_rf.std():.3f}') 


grid = GridSearchCV(pipe_rf, param_grid, cv=5, scoring='neg_root_mean_squared_error')
grid.fit(x_train, y_train)

print('Best params:', grid.best_params_)
print(f'Best CV RMSE: {-grid.best_score_:.3f}')
print(f'Test RMSE:    {-grid.score(x_test, y_test):.3f}')





