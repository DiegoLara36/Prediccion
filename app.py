"""
Dashboard interactivo para predicción de acciones con LSTM (PyTorch).
Ejecutar con: streamlit run app.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
#sys.path.insert(0, r'C:\pt_pkg')
#os.add_dll_directory(r'C:\pt_pkg\torch\lib')

# IMPORTANTE: importar torch ANTES que otras libs para evitar conflicto de DLLs
import torch  # noqa: E402

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import config
from src.data_loader import get_stock_data
from src.preprocessor import DataPreprocessor
from src.lstm_model import build_lstm_model
from src.trainer import ModelTrainer


# ════════════════════════════════════════════════════════════════
# CONFIGURACIÓN DE PÁGINA
# ════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="📈 LSTM Stock Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ════════════════════════════════════════════════════════════════
# CSS PERSONALIZADO
# ════════════════════════════════════════════════════════════════
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    .stApp { font-family: 'Inter', sans-serif; }

    .main-header {
        text-align: center;
        padding: 2rem 0 1rem;
        background: linear-gradient(135deg, #0D1117 0%, #161B22 50%, #1a1f2e 100%);
        border-radius: 16px;
        margin-bottom: 2rem;
        border: 1px solid rgba(0, 212, 255, 0.15);
        box-shadow: 0 4px 30px rgba(0, 212, 255, 0.08);
    }
    .main-header h1 {
        font-size: 2.5rem; font-weight: 800;
        background: linear-gradient(135deg, #00D4FF, #7B61FF, #FF6B35);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .main-header p { color: #8B949E; font-size: 1.1rem; font-weight: 300; }

    .metric-card {
        background: linear-gradient(135deg, #161B22, #1a1f2e);
        border-radius: 12px; padding: 1.5rem; text-align: center;
        border: 1px solid rgba(255, 255, 255, 0.06);
        box-shadow: 0 2px 15px rgba(0, 0, 0, 0.3);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 25px rgba(0, 212, 255, 0.12);
    }
    .metric-value {
        font-size: 2rem; font-weight: 700; color: #00D4FF; margin: 0.3rem 0;
    }
    .metric-label {
        font-size: 0.85rem; color: #8B949E;
        text-transform: uppercase; letter-spacing: 1px; font-weight: 500;
    }
    .metric-value.orange { color: #FF6B35; }
    .metric-value.gold { color: #FFD700; }
    .metric-value.green { color: #00FF88; }
    .metric-value.purple { color: #7B61FF; }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0D1117 0%, #161B22 100%);
    }
    section[data-testid="stSidebar"] .stMarkdown h1 { color: #00D4FF; font-size: 1.4rem; }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════
# HEADER
# ════════════════════════════════════════════════════════════════
st.markdown("""
<div class="main-header">
    <h1>🧠 LSTM Stock Predictor</h1>
    <p>Modelo de predicción de acciones con Deep Learning · PyTorch</p>
</div>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("# ⚙️ Configuración")
    st.markdown("---")

    st.markdown("### 📊 Datos")
    ticker_name = st.selectbox("Acción / Índice", options=list(config.AVAILABLE_TICKERS.keys()), index=0)
    ticker = config.AVAILABLE_TICKERS[ticker_name]

    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Desde", value=pd.to_datetime(config.START_DATE))
    with col2:
        end_date = st.date_input("Hasta", value=pd.to_datetime(config.END_DATE))

    force_download = st.checkbox("🔄 Forzar descarga", value=False)

    st.markdown("---")
    st.markdown("### 🧠 Modelo LSTM")
    sequence_length = st.slider("Ventana temporal (días)", 20, 120, config.SEQUENCE_LENGTH, 5)
    epochs = st.slider("Épocas máximas", 10, 200, config.EPOCHS, 5)
    batch_size = st.select_slider("Batch size", [8, 16, 32, 64, 128], value=config.BATCH_SIZE)

    with st.expander("🔧 Avanzado"):
        lstm_units_1 = st.slider("LSTM Layer 1 units", 32, 256, config.LSTM_UNITS_1, 16)
        lstm_units_2 = st.slider("LSTM Layer 2 units", 16, 128, config.LSTM_UNITS_2, 8)
        dropout_rate = st.slider("Dropout rate", 0.0, 0.5, config.DROPOUT_RATE, 0.05)
        learning_rate = st.select_slider("Learning rate", [0.0001, 0.0005, 0.001, 0.005, 0.01], value=config.LEARNING_RATE)

    st.markdown("---")
    st.markdown("### 🔮 Proyección")
    future_days = st.slider("Días a proyectar", 5, 90, config.FUTURE_DAYS, 5)

    st.markdown("---")
    run_button = st.button("🚀 EJECUTAR MODELO", use_container_width=True, type="primary")


# ════════════════════════════════════════════════════════════════
# FUNCIONES PLOTLY
# ════════════════════════════════════════════════════════════════
def create_price_chart(data, ticker):
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=data.index, open=data['Open'], high=data['High'],
        low=data['Low'], close=data['Close'], name='OHLC',
        increasing_line_color='#00FF88', decreasing_line_color='#FF4444',
    ))
    fig.update_layout(
        title=dict(text=f'📊 {ticker} — Precio Histórico', font=dict(size=18)),
        template='plotly_dark', paper_bgcolor='#0D1117', plot_bgcolor='#161B22',
        xaxis_rangeslider_visible=False, height=500,
        margin=dict(l=60, r=30, t=60, b=40),
        xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(gridcolor='rgba(255,255,255,0.05)', title='Precio (USD)'),
    )
    return fig


def create_prediction_chart(dates_test, y_real, y_pred, ticker, metrics):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates_test, y=y_real, mode='lines', name='Precio Real',
                             line=dict(color='#00D4FF', width=2.5)))
    fig.add_trace(go.Scatter(x=dates_test, y=y_pred, mode='lines', name='Predicción LSTM',
                             line=dict(color='#FF6B35', width=2.5, dash='dot')))
    fig.add_trace(go.Scatter(
        x=list(dates_test) + list(dates_test)[::-1],
        y=list(y_real) + list(y_pred)[::-1],
        fill='toself', fillcolor='rgba(255, 107, 53, 0.08)',
        line=dict(color='rgba(0,0,0,0)'), showlegend=False, name='Error',
    ))
    fig.update_layout(
        title=dict(text=f'🧠 Predicción LSTM vs Real — {ticker}', font=dict(size=18)),
        template='plotly_dark', paper_bgcolor='#0D1117', plot_bgcolor='#161B22',
        height=500, margin=dict(l=60, r=30, t=60, b=40),
        xaxis=dict(gridcolor='rgba(255,255,255,0.05)', title='Fecha'),
        yaxis=dict(gridcolor='rgba(255,255,255,0.05)', title='Precio (USD)'),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1,
                    bgcolor='rgba(22,27,34,0.8)', bordercolor='rgba(255,255,255,0.1)'),
    )
    return fig


def create_training_chart(history):
    fig = make_subplots(rows=1, cols=2, subplot_titles=('📉 Loss (MSE)', '📊 MAE'))
    epochs_range = list(range(1, len(history.history['loss']) + 1))

    fig.add_trace(go.Scatter(x=epochs_range, y=history.history['loss'], mode='lines',
                             name='Train Loss', line=dict(color='#00D4FF', width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=epochs_range, y=history.history['val_loss'], mode='lines',
                             name='Val Loss', line=dict(color='#FF6B35', width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=epochs_range, y=history.history['mae'], mode='lines',
                             name='Train MAE', line=dict(color='#00D4FF', width=2), showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=epochs_range, y=history.history['val_mae'], mode='lines',
                             name='Val MAE', line=dict(color='#FF6B35', width=2), showlegend=False), row=1, col=2)

    fig.update_layout(
        template='plotly_dark', paper_bgcolor='#0D1117', plot_bgcolor='#161B22',
        height=400, margin=dict(l=60, r=30, t=50, b=40),
        legend=dict(orientation='h', yanchor='bottom', y=1.05, xanchor='center', x=0.25),
    )
    fig.update_xaxes(gridcolor='rgba(255,255,255,0.05)', title_text='Época')
    fig.update_yaxes(gridcolor='rgba(255,255,255,0.05)')
    return fig


def create_projection_chart(data, future_prices, ticker, future_days):
    fig = go.Figure()
    context = min(90, len(data))
    hist_dates = data.index[-context:]
    hist_prices = data['Close'].values[-context:]
    last_date = data.index[-1]
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=future_days)

    fig.add_trace(go.Scatter(x=hist_dates, y=hist_prices, mode='lines', name='Histórico',
                             line=dict(color='#00D4FF', width=3)))
    fig.add_trace(go.Scatter(x=future_dates, y=future_prices, mode='lines+markers',
                             name=f'Proyección ({future_days}d)',
                             line=dict(color='#FFD700', width=3), marker=dict(size=4, color='#FFD700')))
    fig.add_trace(go.Scatter(x=[last_date, future_dates[0]], y=[hist_prices[-1], future_prices[0]],
                             mode='lines', line=dict(color='#FFD700', width=2, dash='dash'), showlegend=False))
    fig.add_vline(x=last_date, line_dash="dot", line_color="rgba(255,255,255,0.4)")
    fig.add_annotation(x=last_date, y=max(hist_prices.max(), future_prices.max()),
                      text="HOY", showarrow=False, font=dict(color="white", size=12), yshift=15)

    change = ((future_prices[-1] - hist_prices[-1]) / hist_prices[-1]) * 100
    arrow = "📈" if change >= 0 else "📉"

    fig.update_layout(
        title=dict(text=f'🔮 Proyección — {ticker} {arrow} {change:+.2f}%', font=dict(size=18)),
        template='plotly_dark', paper_bgcolor='#0D1117', plot_bgcolor='#161B22',
        height=500, margin=dict(l=60, r=30, t=60, b=40),
        xaxis=dict(gridcolor='rgba(255,255,255,0.05)', title='Fecha'),
        yaxis=dict(gridcolor='rgba(255,255,255,0.05)', title='Precio (USD)'),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1,
                    bgcolor='rgba(22,27,34,0.8)'),
    )
    return fig


# ════════════════════════════════════════════════════════════════
# EJECUCIÓN DEL MODELO
# ════════════════════════════════════════════════════════════════
if run_button:
    # ── 1. Descarga ──
    with st.status("📊 Descargando datos...", expanded=True) as status:
        st.write(f"Descargando {ticker} desde Yahoo Finance...")
        data = get_stock_data(ticker=ticker, start_date=str(start_date),
                              end_date=str(end_date), force_download=force_download)
        st.write(f"✅ {len(data)} registros descargados")
        status.update(label="✅ Datos descargados", state="complete")

    st.plotly_chart(create_price_chart(data, ticker), use_container_width=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Precio Actual</div>'
                    f'<div class="metric-value">${data["Close"].iloc[-1]:.2f}</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Máximo Histórico</div>'
                    f'<div class="metric-value orange">${data["High"].max():.2f}</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Mínimo Histórico</div>'
                    f'<div class="metric-value purple">${data["Low"].min():.2f}</div></div>', unsafe_allow_html=True)
    with col4:
        vol_change = ((data['Close'].iloc[-1] - data['Close'].iloc[-30]) / data['Close'].iloc[-30]) * 100
        color = 'green' if vol_change >= 0 else 'orange'
        st.markdown(f'<div class="metric-card"><div class="metric-label">Cambio 30 días</div>'
                    f'<div class="metric-value {color}">{vol_change:+.2f}%</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 2. Preprocesamiento ──
    with st.status("🔧 Preprocesando datos...", expanded=True) as status:
        preprocessor = DataPreprocessor(sequence_length=sequence_length, train_split=config.TRAIN_SPLIT)
        X_train, X_test, y_train, y_test = preprocessor.prepare_data(data, feature_column=config.FEATURE_COLUMN)
        st.write(f"✅ Train: {len(X_train)} | Test: {len(X_test)} secuencias")
        status.update(label="✅ Datos preprocesados", state="complete")

    # ── 3. Entrenamiento ──
    with st.status("🧠 Entrenando modelo LSTM...", expanded=True) as status:
        st.write("Construyendo arquitectura LSTM (PyTorch)...")
        model = build_lstm_model(sequence_length=sequence_length, lstm_units_1=lstm_units_1,
                                  lstm_units_2=lstm_units_2, dense_units=config.DENSE_UNITS,
                                  dropout_rate=dropout_rate, learning_rate=learning_rate)
        trainer = ModelTrainer(model, ticker=ticker, learning_rate=learning_rate)

        st.write(f"Entrenando por máximo {epochs} épocas...")
        history = trainer.train(X_train, y_train, X_test, y_test,
                                epochs=epochs, batch_size=batch_size, verbose=0)

        final_epochs = len(history.history['loss'])
        st.write(f"✅ Entrenamiento completado en {final_epochs} épocas")
        st.write(f"Train Loss: {history.history['loss'][-1]:.6f} | Val Loss: {history.history['val_loss'][-1]:.6f}")
        status.update(label=f"✅ Modelo entrenado ({final_epochs} épocas)", state="complete")

    st.plotly_chart(create_training_chart(history), use_container_width=True)

    # ── 4. Evaluación ──
    with st.status("📊 Evaluando modelo...", expanded=True) as status:
        predictions, y_real, metrics = trainer.evaluate(X_test, preprocessor)
        status.update(label="✅ Modelo evaluado", state="complete")

    st.markdown("### 📊 Métricas del Modelo")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">RMSE</div>'
                    f'<div class="metric-value">${metrics["RMSE"]:.2f}</div></div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">MAE</div>'
                    f'<div class="metric-value orange">${metrics["MAE"]:.2f}</div></div>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="metric-card"><div class="metric-label">R² Score</div>'
                    f'<div class="metric-value gold">{metrics["R²"]:.4f}</div></div>', unsafe_allow_html=True)
    with m4:
        st.markdown(f'<div class="metric-card"><div class="metric-label">MAPE</div>'
                    f'<div class="metric-value green">{metrics["MAPE"]:.2f}%</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    split_idx = int(len(data) * config.TRAIN_SPLIT)
    dates_test = data.index[split_idx + sequence_length:]
    min_len = min(len(dates_test), len(y_real), len(predictions))
    st.plotly_chart(create_prediction_chart(dates_test[:min_len], y_real[:min_len],
                                            predictions[:min_len], ticker, metrics), use_container_width=True)

    # ── 5. Proyección ──
    with st.status(f"🔮 Proyectando {future_days} días...", expanded=True) as status:
        last_sequence = preprocessor.get_last_sequence(data, config.FEATURE_COLUMN)
        future_prices, future_low, future_high = trainer.predict_future(last_sequence, preprocessor, days=future_days, n_samples=100)
        change = ((future_prices[-1] - data['Close'].iloc[-1]) / data['Close'].iloc[-1]) * 100
        st.write(f"Precio actual: ${data['Close'].iloc[-1]:.2f}")
        st.write(f"Proyección día {future_days}: ${future_prices[-1]:.2f} ({change:+.2f}%)")
        status.update(label=f"✅ Proyección completada ({change:+.2f}%)", state="complete")

    st.plotly_chart(create_projection_chart(data, future_prices, ticker, future_days), use_container_width=True)

    with st.expander("📋 Tabla de Proyección Diaria"):
        last_date = data.index[-1]
        proj_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=future_days)
        df_proj = pd.DataFrame({
            'Fecha': proj_dates.strftime('%Y-%m-%d'),
            'Precio Proyectado (USD)': [f"${p:.2f}" for p in future_prices],
            'Cambio vs Hoy (%)': [f"{((p - data['Close'].iloc[-1]) / data['Close'].iloc[-1]) * 100:+.2f}%" for p in future_prices]
        })
        st.dataframe(df_proj, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("""
    <div class="main-header" style="padding: 1.5rem;">
        <h1 style="font-size: 1.8rem;">✅ Análisis Completado</h1>
        <p>Modelo entrenado y proyección generada exitosamente</p>
    </div>
    """, unsafe_allow_html=True)

else:
    st.markdown("""
    <div style="text-align: center; padding: 4rem 2rem; color: #8B949E;">
        <h2 style="color: #C9D1D9; margin-bottom: 1rem;">👈 Configura y ejecuta el modelo</h2>
        <p style="font-size: 1.1rem; max-width: 600px; margin: 0 auto;">
            Selecciona una acción en la barra lateral, ajusta los parámetros del modelo LSTM,
            y presiona <strong style="color: #00D4FF;">🚀 EJECUTAR MODELO</strong> para comenzar.
        </p>
        <br>
        <div style="display: flex; justify-content: center; gap: 2rem; flex-wrap: wrap; margin-top: 1rem;">
            <div class="metric-card" style="flex: 1; max-width: 200px;">
                <div style="font-size: 2rem;">📊</div><div class="metric-label">Descarga datos</div>
            </div>
            <div class="metric-card" style="flex: 1; max-width: 200px;">
                <div style="font-size: 2rem;">🧠</div><div class="metric-label">Entrena LSTM</div>
            </div>
            <div class="metric-card" style="flex: 1; max-width: 200px;">
                <div style="font-size: 2rem;">📈</div><div class="metric-label">Visualiza</div>
            </div>
            <div class="metric-card" style="flex: 1; max-width: 200px;">
                <div style="font-size: 2rem;">🔮</div><div class="metric-label">Proyecta futuro</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
