"""
Práctica N29 — Detección de anomalías en retiros de cajero con Isolation Forest (básico)
=========================================================================================
Detecta retiros de cajero (ATM) potencialmente anómalos usando Isolation Forest.
El modelo aprende el patrón "normal" (monto y hora) y marca como anómalos los
retiros que se desvían (ej. monto muy alto en madrugada).

Conceptos clave:
  - Anomalía       : retiro raro comparado con la mayoría
  - Isolation Forest: aísla rápidamente puntos "raros" sin necesitar etiquetas
  - contamination  : proporción aproximada de anomalías esperadas en los datos

Requisitos:
  pip install numpy matplotlib scikit-learn

Uso:
  python atm_iforest_basico.py
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

# ------------------------------------------------------
# 1) Datos sintéticos tipo retiros de cajero (ATM)
#    x0: monto (MXN)
#    x1: hora del día (0–23)
#    Generamos muchos retiros normales + algunos anómalos
# ------------------------------------------------------
rng = np.random.RandomState(42)

n_normal = 900
n_anom   = 60

# Normales: montos moderados y horarios comunes (10:00–20:00)
amount_n = rng.normal(loc=1200, scale=600,  size=n_normal).clip(100,   6000)
hour_n   = rng.normal(loc=15,   scale=3.5,  size=n_normal).clip(0,       23)

# Anómalos: montos muy altos y/o madrugada
amount_a = rng.normal(loc=9000, scale=1800, size=n_anom).clip(2000,  15000)
hour_a   = rng.normal(loc=2,    scale=2.0,  size=n_anom).clip(0,        23)

Xn = np.column_stack([amount_n, hour_n])
Xa = np.column_stack([amount_a, hour_a])
X  = np.vstack([Xn, Xa]).astype(np.float32)

print("=" * 55)
print("  Práctica N29 — Detección de anomalías en cajero ATM")
print("=" * 55)
print(f"Retiros normales generados  : {n_normal}")
print(f"Retiros anómalos generados  : {n_anom}")
print(f"Total de retiros en dataset : {len(X)}")

# ------------------------------------------------------
# 2) Isolation Forest (no supervisado)
#    contamination ~ proporción esperada de anomalías
# ------------------------------------------------------
model = IsolationForest(
    n_estimators=250,
    contamination=0.06,
    random_state=42
)
pred = model.fit_predict(X)   # 1 = normal, -1 = anómalo

mask_anom  = (pred == -1)
mask_normal = (pred == 1)

print(f"\nRetiros detectados como normales  : {int(mask_normal.sum())}")
print(f"Retiros detectados como anómalos  : {int(mask_anom.sum())}")

# Estadísticas de los anómalos detectados
if mask_anom.sum() > 0:
    X_anom = X[mask_anom]
    print(f"\nAnómalos — monto: "
          f"media={X_anom[:, 0].mean():.0f} MXN, "
          f"min={X_anom[:, 0].min():.0f}, "
          f"max={X_anom[:, 0].max():.0f}")
    print(f"Anómalos — hora : "
          f"media={X_anom[:, 1].mean():.1f}h, "
          f"min={X_anom[:, 1].min():.1f}h, "
          f"max={X_anom[:, 1].max():.1f}h")

# ------------------------------------------------------
# 3) Gráfica 2D: monto vs hora
# ------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 6))

ax.scatter(
    X[mask_normal, 0], X[mask_normal, 1],
    alpha=0.45, s=25, color="steelblue",
    label=f"Normal ({int(mask_normal.sum())})"
)
ax.scatter(
    X[mask_anom, 0], X[mask_anom, 1],
    marker="x", s=90, linewidths=1.8, color="crimson",
    label=f"Anómalo ({int(mask_anom.sum())})"
)

# Líneas de referencia
ax.axhline(y=6,    color="gray", linestyle="--", linewidth=0.8, alpha=0.7,
           label="Hora límite madrugada (6h)")
ax.axvline(x=6000, color="orange", linestyle="--", linewidth=0.8, alpha=0.7,
           label="Monto límite normal (6 000 MXN)")

ax.set_xlabel("Monto (MXN)", fontsize=12)
ax.set_ylabel("Hora del día (0–23)", fontsize=12)
ax.set_title("Isolation Forest — Retiros normales vs anómalos (×)", fontsize=13)
ax.legend(fontsize=10)
ax.set_yticks(range(0, 24, 2))
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("\nInterpretación:")
print("  Los retiros marcados con × tienden a combinarse dos factores de riesgo:")
print("  1. Monto elevado (> 6 000 MXN)")
print("  2. Hora inusual (madrugada, 0–6 h)")
print("  Isolation Forest los aísla porque son los puntos más 'diferentes'")
print("  respecto al patrón mayoritario, sin necesitar etiquetas previas.")