from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
import pickle

data = load_iris()
X, y = data.data, data.target

model = RandomForestClassifier(n_estimators=10)
model.fit(X, y)

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
