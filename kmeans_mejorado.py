import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

MODEL_PATH = "kmeans_model.joblib"
SCALER_PATH = "scaler_kmeans.joblib"

# 1) Datos (4 variables)
X, _ = make_blobs(
    n_samples=900,
    centers=5,
    n_features=4,
    cluster_std=1.6,
    random_state=42
)
print("Forma de X:", X.shape)

# Reescalar a rangos realistas
X2 = X.astype(np.float32).copy()
# ingreso 0-120
X2[:, 0] = (X2[:, 0] - X2[:, 0].min()) / (X2[:, 0].max() - X2[:, 0].min()) * 120.0
# gasto 0-100
X2[:, 1] = (X2[:, 1] - X2[:, 1].min()) / (X2[:, 1].max() - X2[:, 1].min()) * 100.0
# edad 18-70
X2[:, 2] = (X2[:, 2] - X2[:, 2].min()) / (X2[:, 2].max() - X2[:, 2].min()) * (70.0 - 18.0) + 18.0
# visitas 0-30
X2[:, 3] = (X2[:, 3] - X2[:, 3].min()) / (X2[:, 3].max() - X2[:, 3].min()) * 30.0

# 2) Escalado 
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X2).astype(np.float32)
X_scaled = np.ascontiguousarray(X_scaled, dtype=np.float32)
joblib.dump(scaler, SCALER_PATH)
print("Dtype X_scaled:", X_scaled.dtype)

# 3) Elegir k con Silhouette
best_k = None
best_sil = -1
sil_scores = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, random_state=42, n_init=10, algorithm="lloyd")
    labels = km.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    sil_scores.append(float(sil))
    if sil > best_sil:
        best_sil = sil
        best_k = k

print("Silhouette por k (2..8):", [round(s, 4) for s in sil_scores])
print("Mejor k:", best_k, "con silhouette:", round(float(best_sil), 4))

# 4) Entrenar modelo final 
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10, algorithm="lloyd")
labels = kmeans.fit_predict(X_scaled)
print("Dtype cluster_centers_:", kmeans.cluster_centers_.dtype)
joblib.dump(kmeans, MODEL_PATH)
print("Archivos guardados:", MODEL_PATH, "y", SCALER_PATH)

# 5) Visualización PCA (2D)
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(10, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, alpha=0.6, cmap='viridis', s=50)
plt.colorbar(label='Cluster')
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.title("Clustering K-Means (visualización 2D con PCA)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 6) grupos en escala original
centroids_scaled = kmeans.cluster_centers_
centroids = scaler.inverse_transform(centroids_scaled).astype(np.float32)
print("\nCentroides aproximados (ingreso, gasto, edad, visitas):")
for i, c in enumerate(centroids):
    print(i, "=>", [round(float(v), 2) for v in c])
