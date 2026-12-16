# Hoat dong cuoi buoi: so sanh k-NN va MLP tren Iris (slide 62, 79, 81)
import numpy as np, pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
sc = StandardScaler().fit(X_tr)                      # chi hoc tham so tren train
knn = KNeighborsClassifier(5).fit(sc.transform(X_tr), y_tr)
mlp = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0).fit(sc.transform(X_tr), y_tr)

print("k-NN (k=5) test acc:", round(knn.score(sc.transform(X_te), y_te), 3))
print("MLP (16,8) test acc:", round(mlp.score(sc.transform(X_te), y_te), 3))

pred = mlp.predict(sc.transform(X_te))
print("Accuracy:", round(accuracy_score(y_te, pred), 3))
print(confusion_matrix(y_te, pred))
print(classification_report(y_te, pred, target_names=load_iris().target_names))

models = {"Cay quyet dinh": DecisionTreeClassifier(max_depth=3, random_state=0), "k-NN": knn, "MLP": mlp}
for name, m in models.items():
    s = cross_val_score(m, sc.transform(X), y, cv=5)  # kiem tra cheo 5 phan
    print(f"{name:15s} {s.mean():.3f} +/- {s.std():.3f}")
