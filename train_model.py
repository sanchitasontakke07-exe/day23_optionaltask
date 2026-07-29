import pandas as pd
import numpy as np
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
print("Training Started")
# Load Dataset
df = pd.read_csv("diamond.csv")
print("Dataset Loaded")
linear_columns = [
    "carat",
    "depth",
    "table",
    "x",
    "y",
    "z"
]

X_linear = df[linear_columns]
y_linear = df["price"]
linear_model = LinearRegression()
linear_model.fit(
    X_linear,
    y_linear
)
joblib.dump(
    linear_model,
    "linear_model.pkl"
)
joblib.dump(
    linear_columns,
    "linear_columns.pkl"
)
print("Linear Regression Saved")

df["price_class"] = np.where(
    df["price"] >= df["price"].median(),
    1,
    0
)

classification_columns = [
    "carat",
    "depth",
    "table",
    "x",
    "y",
    "z",
    "price"
]
X = df[classification_columns]
y = df["price_class"]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(
    X
)
joblib.dump(
    scaler,
    "scaler.pkl"
)
joblib.dump(
    classification_columns,
    "classification_columns.pkl"
)
logistic_model = LogisticRegression(
    max_iter=1000
)
logistic_model.fit(
    X_scaled,
    y
)
joblib.dump(
    logistic_model,
    "logistic_model.pkl"
)
print("Logistic Saved")
knn_model = KNeighborsClassifier(
    n_neighbors=5
)
knn_model.fit(
    X_scaled,
    y
)
joblib.dump(
    knn_model,
    "knn_model.pkl"
)
print("KNN Saved")
nb_model = GaussianNB()
nb_model.fit(
    X_scaled,
    y
)
joblib.dump(
    nb_model,
    "naive_bayes_model.pkl"
)
print("Naive Bayes Saved")
print("======================")
print("ALL PKL FILES CREATED")
print("======================")