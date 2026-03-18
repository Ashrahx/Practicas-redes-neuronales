"""
Práctica N31 — App Web (Streamlit): Detector de Anomalías en Retiros de Cajero (ATM)
======================================================================================
Aplicación web que recibe los datos de un retiro en cajero y determina si es
NORMAL o ANÓMALO, usando el modelo y scaler guardados en la Práctica N30.

Requisitos:
  - atm_iforest_model.joblib  (generado en Práctica N30)
  - atm_iforest_scaler.joblib (generado en Práctica N30)
  pip install streamlit joblib numpy scikit-learn

Uso:
  streamlit run app_atm_iforest.py
"""

import numpy as np
import joblib
import streamlit as st

# ── Rutas del modelo y escalador ───────────────────────────────────────────────
MODEL_PATH  = "atm_iforest_model.joblib"
SCALER_PATH = "atm_iforest_scaler.joblib"

# ── Configuración de la página ─────────────────────────────────────────────────
st.set_page_config(
    page_title="ATM — Detector de Anomalías",
    page_icon="🏧",
    layout="wide",
)

# ── Estilos personalizados ─────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Fuente principal */
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;500;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
    }

    /* Fondo oscuro tipo terminal financiero */
    .stApp {
        background: linear-gradient(135deg, #0a0e1a 0%, #0d1526 60%, #0a1020 100%);
        color: #c8d8e8;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #060b16;
        border-right: 1px solid #1e3a5f;
    }

    /* Tarjetas de métricas */
    div[data-testid="metric-container"] {
        background: #0d1e35;
        border: 1px solid #1e3a5f;
        border-radius: 8px;
        padding: 16px;
    }

    /* Título principal */
    h1 { color: #4fc3f7 !important; font-family: 'IBM Plex Mono', monospace !important; }
    h2, h3 { color: #81d4fa !important; }

    /* Botón */
    .stButton > button {
        background: linear-gradient(135deg, #1565c0, #0277bd);
        color: white;
        border: none;
        border-radius: 6px;
        font-family: 'IBM Plex Mono', monospace;
        font-weight: 600;
        letter-spacing: 0.05em;
        padding: 0.5rem 1.5rem;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #1976d2, #0288d1);
        transform: translateY(-1px);
        box-shadow: 0 4px 15px rgba(79, 195, 247, 0.3);
    }

    /* Expander */
    .streamlit-expanderHeader {
        background: #0d1e35 !important;
        color: #81d4fa !important;
        border-radius: 6px;
        font-family: 'IBM Plex Mono', monospace;
    }

    /* Separador */
    hr { border-color: #1e3a5f; }

    /* Caption */
    .stCaption { color: #546e7a !important; font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; }

    /* Resultado anómalo */
    .anomaly-box {
        background: linear-gradient(135deg, #1a0a0a, #2d0e0e);
        border: 2px solid #e53935;
        border-radius: 10px;
        padding: 20px 24px;
        margin: 12px 0;
        font-family: 'IBM Plex Mono', monospace;
    }

    /* Resultado normal */
    .normal-box {
        background: linear-gradient(135deg, #0a1a0d, #0e2d14);
        border: 2px solid #43a047;
        border-radius: 10px;
        padding: 20px 24px;
        margin: 12px 0;
        font-family: 'IBM Plex Mono', monospace;
    }

    .result-title {
        font-size: 1.6rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        margin-bottom: 6px;
    }
    .anomaly-box .result-title { color: #ef5350; }
    .normal-box  .result-title { color: #66bb6a; }

    .result-sub {
        font-size: 0.85rem;
        color: #90a4ae;
    }

    /* Score bar container */
    .score-bar-wrap {
        background: #0d1e35;
        border: 1px solid #1e3a5f;
        border-radius: 8px;
        padding: 16px 20px;
        margin: 10px 0;
        font-family: 'IBM Plex Mono', monospace;
    }
    .score-label { font-size: 0.78rem; color: #78909c; margin-bottom: 6px; }
    .score-value { font-size: 1.4rem; font-weight: 600; color: #4fc3f7; }

    /* Tabla de referencia */
    table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
    th { background: #0d1e35; color: #4fc3f7; padding: 8px 12px;
         border-bottom: 1px solid #1e3a5f; font-family: 'IBM Plex Mono', monospace; }
    td { padding: 7px 12px; border-bottom: 1px solid #132035; color: #b0bec5; }
    tr:last-child td { border-bottom: none; }
</style>
""", unsafe_allow_html=True)

# ── Carga del modelo (con caché) ───────────────────────────────────────────────
@st.cache_resource
def load_model():
    mdl = joblib.load(MODEL_PATH)
    scl = joblib.load(SCALER_PATH)
    return mdl, scl

try:
    model, scaler = load_model()
    model_loaded = True
except FileNotFoundError as e:
    model_loaded = False
    st.error(f"❌ No se encontró el archivo: {e}\n\n"
             f"Asegúrate de que `{MODEL_PATH}` y `{SCALER_PATH}` estén en la misma carpeta "
             f"y de haber ejecutado primero `python atm_iforest_mejorado.py` (Práctica N30).")

# ── Encabezado ─────────────────────────────────────────────────────────────────
st.markdown("# 🏧 Detector de Anomalías en Retiros ATM")
st.markdown(
    "Modelo **Isolation Forest** entrenado con 4 variables. "
    "Ingresa los datos del retiro en la barra lateral y presiona **Analizar**."
)
st.markdown("---")

# ── Sidebar: inputs ────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📋 Datos del Retiro")
    st.markdown("---")

    amount = st.number_input(
        "💰 Monto (MXN)",
        min_value=0.0, max_value=20_000.0,
        value=1_200.0, step=50.0,
        help="Monto del retiro en pesos mexicanos."
    )
    hour = st.number_input(
        "🕐 Hora del retiro (0–23)",
        min_value=0.0, max_value=23.0,
        value=15.0, step=1.0,
        help="Hora en formato 24h."
    )
    fails = st.number_input(
        "🔑 Intentos de NIP fallidos",
        min_value=0.0, max_value=10.0,
        value=0.0, step=1.0,
        help="Número de intentos de NIP incorrectos antes del retiro."
    )
    zone = st.selectbox(
        "📍 Zona de riesgo",
        options=[0, 1, 2, 3],
        format_func=lambda x: {0: "0 — Bajo", 1: "1 — Medio", 2: "2 — Alto", 3: "3 — Muy alto"}[x],
        help="Nivel de riesgo de la zona donde se realizó el retiro."
    )

    st.markdown("---")
    analyze = st.button("🔍 Analizar retiro", use_container_width=True)

    st.markdown("---")
    st.markdown("##### 💡 Ejemplos rápidos")
    if st.button("▶ Cargar ejemplo NORMAL", use_container_width=True):
        st.session_state["preset"] = "normal"
        st.rerun()
    if st.button("▶ Cargar ejemplo ANÓMALO", use_container_width=True):
        st.session_state["preset"] = "anomalo"
        st.rerun()

# Presets
if "preset" in st.session_state:
    if st.session_state["preset"] == "normal":
        amount, hour, fails, zone = 1200.0, 15.0, 0.0, 0
    else:
        amount, hour, fails, zone = 12000.0, 2.0, 5.0, 3
    del st.session_state["preset"]

# ── Layout principal: 2 columnas ───────────────────────────────────────────────
col_left, col_right = st.columns([1.1, 0.9], gap="large")

with col_left:
    st.markdown("### 📊 Resumen del retiro")

    c1, c2 = st.columns(2)
    c1.metric("Monto",           f"${amount:,.0f} MXN")
    c2.metric("Hora",            f"{int(hour):02d}:00 h")
    c3, c4 = st.columns(2)
    c3.metric("Intentos fallidos", int(fails))
    zona_labels = {0: "Bajo", 1: "Medio", 2: "Alto", 3: "Muy alto"}
    c4.metric("Zona de riesgo",  f"{zone} — {zona_labels[zone]}")

    # ── Análisis ──────────────────────────────────────────────────────────────
    if model_loaded and (analyze or "result" in st.session_state):

        x   = np.array([[amount, hour, fails, float(zone)]], dtype=np.float32)
        x_s = scaler.transform(x).astype(model.offset_.dtype)
        pred   = int(model.predict(x_s)[0])          # -1 = anómalo, 1 = normal
        score  = float(model.decision_function(x_s)[0])

        st.session_state["result"] = (pred, score)

        st.markdown("---")
        st.markdown("### 🎯 Resultado")

        if pred == -1:
            st.markdown(f"""
            <div class="anomaly-box">
                <div class="result-title">⚠️ ANÓMALO</div>
                <div class="result-sub">Posible retiro inusual o fraudulento.<br>
                Se recomienda revisión adicional.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="normal-box">
                <div class="result-title">✅ NORMAL</div>
                <div class="result-sub">El retiro sigue el patrón habitual<br>
                detectado por el modelo.</div>
            </div>
            """, unsafe_allow_html=True)

        # Score
        st.markdown(f"""
        <div class="score-bar-wrap">
            <div class="score-label">SCORE DE ANOMALÍA
                (valores negativos → más anómalo)</div>
            <div class="score-value">{score:+.4f}</div>
        </div>
        """, unsafe_allow_html=True)

        # Indicadores de riesgo individuales
        st.markdown("#### 🔎 Indicadores de riesgo")
        r_monto  = "🔴 Alto"   if amount  > 6000  else ("🟡 Medio" if amount  > 3000  else "🟢 Bajo")
        r_hora   = "🔴 Alto"   if hour    < 6     else ("🟡 Medio" if hour    < 9     else "🟢 Bajo")
        r_fails  = "🔴 Alto"   if fails   >= 3    else ("🟡 Medio" if fails   >= 1    else "🟢 Bajo")
        r_zona   = "🔴 Alto"   if zone    >= 2    else ("🟡 Medio" if zone    == 1    else "🟢 Bajo")

        ind_data = {
            "Variable":         ["Monto",      "Hora",      "Intentos fallidos", "Zona de riesgo"],
            "Valor":            [f"${amount:,.0f}", f"{int(hour):02d}:00 h", int(fails), f"{zona_labels[zone]}"],
            "Nivel de riesgo":  [r_monto,       r_hora,      r_fails,             r_zona],
        }

        header_cols = st.columns(3)
        header_cols[0].markdown("**Variable**")
        header_cols[1].markdown("**Valor**")
        header_cols[2].markdown("**Riesgo**")
        st.markdown("---")
        for var, val, rsk in zip(ind_data["Variable"], ind_data["Valor"], ind_data["Nivel de riesgo"]):
            rc1, rc2, rc3 = st.columns(3)
            rc1.write(var)
            rc2.write(val)
            rc3.write(rsk)

with col_right:
    # ── Panel informativo ──────────────────────────────────────────────────────
    st.markdown("### 📖 Guía rápida")

    with st.expander("¿Cómo funciona Isolation Forest?", expanded=True):
        st.markdown("""
**Isolation Forest** es un algoritmo de detección de anomalías *no supervisado*.

1. Construye muchos árboles de decisión aleatorios.
2. Los puntos **anómalos** son más fáciles de aislar → requieren menos divisiones.
3. El **score** mide qué tan rápido se aisló el punto:
   - Score **negativo** → anómalo (aislado rápido)
   - Score **positivo** → normal (necesita más divisiones)

No necesita etiquetas previas: aprende el patrón normal y detecta lo que se desvía.
        """)

    with st.expander("Ejemplos de referencia"):
        st.markdown("""
| Tipo      | Monto     | Hora  | Intentos | Zona     |
|-----------|-----------|-------|----------|----------|
| ✅ Normal  | \$1 200   | 15 h  | 0        | Bajo     |
| ✅ Normal  | \$2 500   | 12 h  | 1        | Medio    |
| ⚠️ Anómalo | \$12 000  | 02 h  | 5        | Muy alto |
| ⚠️ Anómalo | \$14 500  | 03 h  | 4        | Alto     |
        """)

    with st.expander("Archivos del modelo"):
        st.markdown(f"""
- **`{MODEL_PATH}`** — Isolation Forest entrenado con 350 estimadores
- **`{SCALER_PATH}`** — StandardScaler ajustado a los datos de entrenamiento

Generados con `python atm_iforest_mejorado.py` (Práctica N30).
        """)

    with st.expander("Aviso importante"):
        st.markdown("""
Este modelo fue entrenado con **datos sintéticos**.
Para uso en producción, entrena con el historial real de retiros de tu institución
y ajusta `contamination` según la tasa real de fraude observada.
        """)

st.markdown("---")
st.caption(
    "Práctica N31 · Isolation Forest · "
    "atm_iforest_model.joblib + atm_iforest_scaler.joblib (Práctica N30)"
)