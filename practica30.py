"""
Práctica N30 — Retiros ATM: 4 variables, métricas (Precision/Recall/F1) y guardado
====================================================================================
Mejora la detección de anomalías en retiros de cajero usando 4 variables,
escalado con StandardScaler, evaluación con etiquetas sintéticas y guardado
del modelo y escalador para su uso en una aplicación.

Variables:
  f0: monto (MXN)         — 0 a 15 000
  f1: hora (0–23)         — hora del retiro
  f2: intentos_fallidos   — intentos de NIP fallidos previos (0–10)
  f3: zona_riesgo         — 0=bajo, 1=medio, 2=alto, 3=muy alto

Etiquetas sintéticas (solo para evaluar):
  y = 0  →  retiro normal
  y = 1  →  retiro anómalo (posible fraude)

Requisitos:
  pip install numpy matplotlib scikit-learn joblib

Uso:
  python atm_iforest_mejorado.py
"""

import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay
)

# ------------------------------------------------------
# Rutas de guardado
# ------------------------------------------------------
MODEL_PATH  = "atm_iforest_model.joblib"
SCALER_PATH = "atm_iforest_scaler.joblib"

rng = np.random.RandomState(42)

# ------------------------------------------------------
# 1) Dataset sintético de retiros ATM (4 variables)
# ------------------------------------------------------
n_normal = 3500
n_anom   = 220

# — Retiros normales —
amount_n = rng.normal(1400,  650, n_normal).clip(100,  7000)
hour_n   = rng.normal(15,    3.8, n_normal).clip(0,      23)
fails_n  = rng.poisson(0.3,       n_normal).clip(0,       3)   # casi siempre 0
zone_n   = rng.choice([0, 1, 2], size=n_normal, p=[0.55, 0.35, 0.10])

# — Retiros anómalos (posible fraude) —
# monto alto + madrugada + varios intentos fallidos + zona de riesgo alta
amount_a = rng.normal(9500, 1800, n_anom).clip(2000, 15000)
hour_a   = rng.normal(2.2,   2.1, n_anom).clip(0,      23)
fails_a  = rng.poisson(3.0,        n_anom).clip(0,      10)
zone_a   = rng.choice([2, 3], size=n_anom, p=[0.35, 0.65])

Xn = np.column_stack([amount_n, hour_n, fails_n, zone_n])
Xa = np.column_stack([amount_a, hour_a, fails_a, zone_a])
X  = np.vstack([Xn, Xa]).astype(np.float32)
y  = np.array([0] * len(Xn) + [1] * len(Xa), dtype=int)

print("=" * 60)
print("  Práctica N30 — Detección de anomalías ATM (4 variables)")
print("=" * 60)
print(f"Retiros normales : {n_normal}")
print(f"Retiros anómalos : {n_anom}")
print(f"Total dataset    : {len(X)}")
print(f"Proporción anomalías: {y.mean():.2%}")

# ------------------------------------------------------
# 2) Split estratificado 75 / 25
# ------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print(f"\nTrain: {len(X_train)} muestras  |  Test: {len(X_test)} muestras")
print(f"  Anómalos en train: {y_train.sum()}  |  Anómalos en test: {y_test.sum()}")

# ------------------------------------------------------
# 3) Escalado con StandardScaler
# ------------------------------------------------------
scaler     = StandardScaler()
X_train_s  = scaler.fit_transform(X_train).astype(np.float32)
X_test_s   = scaler.transform(X_test).astype(np.float32)
joblib.dump(scaler, SCALER_PATH)
print(f"\nEscalador guardado en: '{SCALER_PATH}'")

# ------------------------------------------------------
# 4) Entrenamiento Isolation Forest (no supervisado)
#    contamination = proporción real de anómalos en train
# ------------------------------------------------------
cont  = float(y_train.mean())
model = IsolationForest(n_estimators=350, contamination=cont, random_state=42)
model.fit(X_train_s)
joblib.dump(model, MODEL_PATH)
print(f"Modelo guardado en : '{MODEL_PATH}'")
print(f"Contamination usada: {cont:.4f}")

# ------------------------------------------------------
# 5) Predicción y métricas
#    Isolation Forest: -1 = anómalo, 1 = normal
# ------------------------------------------------------
pred   = model.predict(X_test_s)
y_pred = (pred == -1).astype(int)   # convertir: 1 = anómalo

prec = precision_score(y_test, y_pred, zero_division=0)
rec  = recall_score(y_test, y_pred,    zero_division=0)
f1   = f1_score(y_test, y_pred,        zero_division=0)

print("\n" + "-" * 40)
print(f"  Precision : {prec:.4f}")
print(f"  Recall    : {rec:.4f}")
print(f"  F1        : {f1:.4f}")
print("-" * 40)
print(f"\nArchivos generados: '{MODEL_PATH}' y '{SCALER_PATH}'")

# Desglose de predicciones en test
tp = int(((y_pred == 1) & (y_test == 1)).sum())
fp = int(((y_pred == 1) & (y_test == 0)).sum())
fn = int(((y_pred == 0) & (y_test == 1)).sum())
tn = int(((y_pred == 0) & (y_test == 0)).sum())
print(f"\n  VP (detectados correctamente como anómalos): {tp}")
print(f"  FP (normales marcados como anómalos)       : {fp}")
print(f"  FN (anómalos no detectados)                : {fn}")
print(f"  VN (normales correctamente identificados)  : {tn}")

# ------------------------------------------------------
# 6) Matriz de confusión
# ------------------------------------------------------
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal (0)", "Anómalo (1)"]
)
fig, ax = plt.subplots(figsize=(5, 4))
disp.plot(values_format="d", colorbar=False, ax=ax)
ax.set_title("Matriz de confusión — Retiros ATM\n(Anómalo = 1)", fontsize=12)
plt.tight_layout()
plt.show()

# ------------------------------------------------------
# 7) Gráfica 2D: monto vs hora (test set)
# ------------------------------------------------------
mask_anom_true = (y_test == 1)
mask_anom_pred = (y_pred == 1)
mask_ok        = (~mask_anom_true) & (~mask_anom_pred)   # normal correcto
mask_fp        = mask_anom_pred & (~mask_anom_true)       # falso positivo
mask_tp        = mask_anom_pred & mask_anom_true          # verdadero positivo
mask_fn        = (~mask_anom_pred) & mask_anom_true       # falso negativo

fig, ax = plt.subplots(figsize=(10, 6))

ax.scatter(X_test[mask_ok, 0],  X_test[mask_ok, 1],
           alpha=0.35, s=18, color="steelblue",  label="Normal (correcto)")
ax.scatter(X_test[mask_fp, 0],  X_test[mask_fp, 1],
           alpha=0.7,  s=50, color="orange",     label=f"Falso positivo ({mask_fp.sum()})", marker="^")
ax.scatter(X_test[mask_tp, 0],  X_test[mask_tp, 1],
           alpha=0.9,  s=70, color="crimson",    label=f"Anómalo detectado (VP={tp})", marker="x",
           linewidths=1.8)
ax.scatter(X_test[mask_fn, 0],  X_test[mask_fn, 1],
           alpha=0.9,  s=70, color="purple",     label=f"Anómalo perdido (FN={fn})", marker="D")

ax.axhline(y=6,    color="gray",   linestyle="--", linewidth=0.8, alpha=0.6, label="6 h (madrugada)")
ax.axvline(x=6000, color="goldenrod", linestyle="--", linewidth=0.8, alpha=0.6, label="6 000 MXN")

ax.set_xlabel("Monto (MXN)", fontsize=12)
ax.set_ylabel("Hora del día (0–23)", fontsize=12)
ax.set_title(
    f"Isolation Forest — Test set  |  P={prec:.2f}  R={rec:.2f}  F1={f1:.2f}",
    fontsize=12
)
ax.legend(fontsize=9, loc="upper right")
ax.set_yticks(range(0, 24, 2))
ax.grid(True, alpha=0.25)

plt.tight_layout()
plt.show()

# ------------------------------------------------------
# 8) Cómo usar el modelo guardado en otra aplicación
# ------------------------------------------------------
print("\nEjemplo de uso del modelo guardado:")
print("  import joblib, numpy as np")
print(f"  modelo = joblib.load('{MODEL_PATH}')")
print(f"  scaler = joblib.load('{SCALER_PATH}')")
print("  # [monto, hora, intentos_fallidos, zona_riesgo]")
print("  retiro = np.array([[11000, 3, 4, 3]], dtype='float32')")
print("  retiro_s = scaler.transform(retiro)")
print("  resultado = modelo.predict(retiro_s)   # -1 = anómalo, 1 = normal")
print("  print('Anómalo' if resultado[0] == -1 else 'Normal')")