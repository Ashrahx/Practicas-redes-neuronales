import sys
import numpy as np
import joblib
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QFormLayout,
    QLineEdit, QPushButton, QLabel, QMessageBox
)

MODEL_PATH = "kmeans_model.joblib"
SCALER_PATH = "scaler_kmeans.joblib"

FIELDS = [
    ("ingreso", "Ingreso (0-120)"),
    ("gasto", "Gasto (0-100)"),
    ("edad", "Edad (18-70)"),
    ("visitas", "Visitas/mes (0-30)"),
]

# Leyendas de segmentos (texto "tipo marketing" / interpretativo)
SEGMENT_HINTS = {
    0: "Alto ingreso / alto gasto",
    1: "Alto ingreso / bajo gasto",
    2: "Bajo ingreso / alto gasto",
    3: "Bajo ingreso / bajo gasto",
    4: "Ingreso medio / gasto medio",
    5: "Alto ingreso / gasto medio",
    6: "Ingreso medio / alto gasto",
    7: "Ingreso medio / bajo gasto",
}

class App(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Asignación de Segmento (K-Means)")
        
        # Cargar modelo y scaler
        self.kmeans = joblib.load(MODEL_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        
        layout = QVBoxLayout()
        form = QFormLayout()
        
        self.inputs = {}
        for key, label in FIELDS:
            e = QLineEdit()
            e.setPlaceholderText("Ej: 55.5")
            self.inputs[key] = e
            form.addRow(label + ":", e)
            
        layout.addLayout(form)
        
        self.btn = QPushButton("Asignar segmento")
        self.btn.clicked.connect(self.assign_cluster)
        layout.addWidget(self.btn)
        
        self.out = QLabel("Ingresa valores y presiona Asignar segmento")
        layout.addWidget(self.out)
        
        self.setLayout(layout)
        self.resize(420, 300)
        
    def assign_cluster(self):
        try:
            vals = []
            for key, _ in FIELDS:
                txt = self.inputs[key].text().strip()
                if txt == "":
                    raise ValueError(f"Falta el campo: {key}")
                vals.append(float(txt))
                
            x = np.array(vals, dtype=np.float32).reshape(1, -1)
            x_scaled = self.scaler.transform(x).astype(np.float32)
            
            cluster = int(self.kmeans.predict(x_scaled)[0])
            hint = SEGMENT_HINTS.get(
                cluster,
                "Segmento detectado. (No hay descripción para este cluster)"
            )
            
            self.out.setText(f"Segmento (cluster): {cluster}\n{hint}")
        except Exception as e:
            QMessageBox.warning(self, "Error", str(e))

if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = App()
    w.show()
    sys.exit(app.exec_())