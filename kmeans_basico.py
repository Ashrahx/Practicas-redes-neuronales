import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

# 1) Generar datos sintéticos (2 variables): 'Ingreso' y 'Gasto'
X, _ = make_blobs(
    n_samples=600,
    centers=4,
    cluster_std=1.2,
    random_state=42
)

# Escalar para que parezca un caso "tipo cliente"
# (solo para visual: ingreso ~ 0-100, gasto ~ 0-100)
X_vis = X.copy()
X_vis[:, 0] = (X_vis[:, 0] - X_vis[:, 0].min()) / (X_vis[:, 0].max() - X_vis[:, 0].min()) * 100
X_vis[:, 1] = (X_vis[:, 1] - X_vis[:, 1].min()) / (X_vis[:, 1].max() - X_vis[:, 1].min()) * 100

# 2) Entrenar K-Means
k = 4
kmeans = KMeans(n_clusters=k, random_state=42, n_init="auto")
labels = kmeans.fit_predict(X_vis)
centroids = kmeans.cluster_centers_

print("Inercia (SSE):", kmeans.inertia_)
print("Centroides:\n", centroids)

# 3) Graficar
plt.figure(figsize=(10, 6))
plt.scatter(X_vis[:, 0], X_vis[:, 1], c=labels, alpha=0.6, cmap='viridis', s=50)
plt.scatter(centroids[:, 0], centroids[:, 1], marker="X", s=200, c='red', edgecolors='black', linewidths=2)
plt.xlabel("Ingreso (escala 0-100)")
plt.ylabel("Gasto (escala 0-100)")
plt.title("K-Means básico: Segmentos de clientes (sintético)")
plt.grid(True, alpha=0.3)
plt.show()
