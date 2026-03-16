from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

X,y = load_breast_cancer(return_X_y=True)

x_train, x_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)


model=LogisticRegression(max_iter=1000)
model.fit(x_train, y_train)

y_pred= model.predict(x_test)

print(classification_report(y_test, y_pred))
