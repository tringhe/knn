# -*- coding: utf-8 -*-
import math
from collections import Counter

X_train = [
    [150, 7],
    [170, 8],
    [140, 7],
    [200, 9],
    [210, 10],
    [190, 8]
]

y_train = ['Tao', 'Tao', 'Tao', 'Cam', 'Cam', 'Cam']

def euclidean_distance(x1, x2):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(x1, x2)))

def knn_predict(X_train, y_train, x_new, k=3):
    distances = []
    for x_train, y in zip(X_train, y_train):
        dist = euclidean_distance(x_train, x_new)
        distances.append((dist, y))
    distances.sort(key=lambda x: x[0])
    k_nearest = distances[:k]
    labels = [label for (_, label) in k_nearest]
    most_common = Counter(labels).most_common(1)[0][0]
    return most_common

x_new = [180, 8]
predicted_label = knn_predict(X_train, y_train, x_new, k=3)
print(f"Diem {x_new} duoc du doan la: {predicted_label}")
