"""
Configuración central del proyecto de predicción de acciones con LSTM.
Todos los hiperparámetros y rutas se definen aquí.
"""
import sys
import os
from datetime import datetime
# PyTorch instalado en ruta corta (limitación de Windows con rutas largas)
sys.path.insert(0, r'C:\pt_pkg')

# ============================================================
# Rutas del proyecto
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Crear directorios si no existen
for directory in [DATA_DIR, MODELS_DIR, RESULTS_DIR]:
    os.makedirs(directory, exist_ok=True)

# ============================================================
# Parámetros de datos
# ============================================================
TICKER = "AAPL"                  # Ticker por defecto
START_DATE = "2015-01-01"        # Fecha de inicio de datos históricos
END_DATE = datetime.now().strftime("%Y-%m-%d")          # Fecha de fin
FEATURE_COLUMN = "Close"        # Columna a predecir (precio de cierre)

# ============================================================
# Parámetros del modelo LSTM
# ============================================================
SEQUENCE_LENGTH = 60             # Ventana temporal (días de entrada)
TRAIN_SPLIT = 0.8                # Proporción de datos de entrenamiento
LSTM_UNITS_1 = 128               # Unidades en la primera capa LSTM
LSTM_UNITS_2 = 64                # Unidades en la segunda capa LSTM
DENSE_UNITS = 32                 # Unidades en la capa densa
DROPOUT_RATE = 0.2               # Tasa de dropout

# ============================================================
# Parámetros de entrenamiento
# ============================================================
EPOCHS = 50                      # Número máximo de épocas
BATCH_SIZE = 32                  # Tamaño de batch
LEARNING_RATE = 0.001            # Tasa de aprendizaje inicial
PATIENCE_EARLY_STOP = 10         # Paciencia para early stopping
PATIENCE_REDUCE_LR = 5          # Paciencia para reducir learning rate

# ============================================================
# Parámetros de predicción
# ============================================================
FUTURE_DAYS = 30                 # Días a proyectar al futuro

# ============================================================
# Tickers disponibles para el dashboard
# ============================================================
AVAILABLE_TICKERS = {
    "Apple (AAPL)": "AAPL",
    "Google (GOOGL)": "GOOGL",
    "Microsoft (MSFT)": "MSFT",
    "Amazon (AMZN)": "AMZN",
    "Broadcom": "AVGO",
    "Meta (META)": "META",
    "NVIDIA (NVDA)": "NVDA",
    "AMD": "AMD",
    "Micron": "MU",
    "Qualcomm": "QCOM",
    "NASDAQ (^IXIC)": "^IXIC",
}
# ── Modo de modelado ──
MODE = "return"   # "return" (recomendado: predice log-retornos) | "price" (precio absoluto)