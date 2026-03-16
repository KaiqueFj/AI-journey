from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# from sklearn.tree import DecisionTreeClassifier

X,y = load_digits(return_X_y=True)

x_train, x_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)

# model = DecisionTreeClassifier()

model = RandomForestClassifier(max_depth=5)


model.fit(x_train, y_train)
y_pred = model.predict(x_test)

print ('Accuracy: %.2f%%' % (accuracy_score(y_test, y_pred) * 100))
