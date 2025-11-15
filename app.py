import streamlit as st
import torch
import torch.nn as nn
import numpy as np
from datetime import datetime
import plotly.graph_objects as go
import time

st.set_page_config(page_title="ULTRABET v16.1 Móvil", page_icon="🧠", layout="wide")

st.markdown("""
<h1 style='text-align: center; color: #FF006E;'>ULTRABET <span style='color: #FFD700;'>v16.1</span> — MÓVIL</h1>
<p style='text-align: center; color: #3A86FF;'>{}</p>
""".format(datetime.now().strftime('%d/%m/%Y %H:%M')), unsafe_allow_html=True)

class SportsLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(5, 64, 2, batch_first=True)
        self.fc = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.sigmoid(self.fc(out[:, -1, :]))

@st.cache_resource
def load_model():
    model = SportsLSTM()
    # Fallback entrenamiento rápido para móvil
    X = torch.randn(200, 10, 5)
    y = torch.randint(0, 2, (200, 1)).float()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    crit = nn.BCELoss()
    model.train()
    for _ in range(10):
        opt.zero_grad()
        out = model(X)
        loss = crit(out, y)
        loss.backward()
        opt.step()
    model.eval()
    return model

model = load_model()

def predict(cuota, xg, pos):
    seq = torch.tensor(np.tile([cuota, xg, pos/100, 60, 5], (1,10,1)), dtype=torch.float32)
    return model(seq).item()

def sim_quant(xg_h, xg_a, sims=5000):
    gh = np.random.poisson(xg_h, sims)
    ga = np.random.poisson(xg_a, sims)
    p_h = np.mean(gh > ga)
    p_d = np.mean(gh == ga)
    return p_h, p_d

def emotional(h):
    neg = sum(1 for l in h.split('\n') if any(w in l.lower() for w in ['lesion', 'escandalo']))
    pos = sum(1 for l in h.split('\n') if any(w in l.lower() for w in ['victoria', 'gana']))
    n = max(1, len(h.split('\n')))
    return neg/n, pos/n

tab1, tab2, tab3 = st.tabs(["🧠 Neural", "😊 Emoción", "⚛️ Cuántico"])

with tab1:
    st.header("Predicción Rápida")
    cuota = st.number_input("Cuota Media", 1.5, 5.0, 2.0)
    xg = st.slider("xG Local", 0.5, 4.0, 1.8)
    pos = st.slider("Posesión %", 30, 70, 55)
    if st.button("Predecir"):
        prob = predict(cuota, xg, pos)
        st.metric("Victoria Local", f"{prob:.1%}")

with tab2:
    st.header("Emoción Mercado")
    h = st.text_area("Titulares", "Victoria esperada\nLesión clave", height=100)
    if st.button("Analizar"):
        panic, eu = emotional(h)
        st.metric("Pánico", f"{panic:.1%}")
        st.metric("Euforia", f"{eu:.1%}")

with tab3:
    st.header("Simulador")
    xg_h = st.slider("xG Home", 0.5, 4.0, 1.8)
    xg_a = st.slider("xG Away", 0.5, 4.0, 1.2)
    cuota = st.number_input("Cuota", 1.5, 5.0, 2.1)
    if st.button("Simular"):
        p_h, p_d = sim_quant(xg_h, xg_a)
        p_a = 1 - p_h - p_d
        ev = p_h * (cuota - 1) - (p_d + p_a)
        st.metric("Home Win", f"{p_h:.1%}")
        st.success(f"EV: {ev:+.3f}")

st.markdown("---")
st.markdown("<p style='text-align: center; color: #666;'>+18 | Juego Responsable | <a href='https://www.juegoresponsable.es'>Autoexclusión</a> | 900 200 225</p>", unsafe_allow_html=True)
streamlit
torch
numpy
plotly
