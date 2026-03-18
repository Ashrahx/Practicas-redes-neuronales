import sys
import numpy as np
import joblib
import tensorflow as tf
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QFormLayout,
    QLineEdit, QPushButton, QLabel, QMessageBox
)

MODEL_PATH = "california_reg.keras"
SCALER_PATH = "scaler.joblib"

FEATURES = [
    ("MedInc", "Ingreso medio"),
    ("HouseAge", "Antigüedad media"),
    ("AveRooms", "Prom. habitaciones"),
    ("AveBedrms", "Prom. recámaras"),
    ("Population", "Población"),
    ("AveOccup", "Ocupación prom."),
    ("Latitude", "Latitud"),
    ("Longitude", "Longitud"),
]

class App(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Predicción de Vivienda (California Housing)")
        
        # Cargar modelo y scaler
        self.model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        self.scaler = joblib.load(SCALER_PATH)
        
        self.inputs = {}
        layout = QVBoxLayout()
        form = QFormLayout()
        
        for key, label in FEATURES:
            e = QLineEdit()
            e.setPlaceholderText("Ej: 3.5")
            self.inputs[key] = e
            form.addRow(label + ":", e)
        
        layout.addLayout(form)
        
        self.btn = QPushButton("Predecir")
        self.btn.clicked.connect(self.predict)
        layout.addWidget(self.btn)
        
        self.out = QLabel("Ingresa valores y presiona Predecir")
        layout.addWidget(self.out)
        
        self.setLayout(layout)
        self.resize(420, 380)
    
    def predict(self):
        try:
            values = []
            for key, _ in FEATURES:
                txt = self.inputs[key].text().strip()
                if txt == "":
                    raise ValueError(f"Falta el valor de {key}")
                values.append(float(txt))
            
            x = np.array(values, dtype="float32").reshape(1, -1)
            x_scaled = self.scaler.transform(x)
            pred = float(self.model.predict(x_scaled, verbose=0)[0][0])
            
            # Nota: la salida y está en "cientos de miles" aprox.
            # Ej: 2.5 ~ 250,000 (aprox.)
            self.out.setText(f"Predicción (MedHouseVal): {pred:.3f} (~ {pred*100000:.0f} USD aprox.)")
        except Exception as e:
            QMessageBox.warning(self, "Error", str(e))

if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = App()
    w.show()
    sys.exit(app.exec_())
