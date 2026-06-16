"""
Preprocesamiento para LSTM de series temporales financieras.
Mejoras: sin data leakage (scaler fit solo con train) y modelado de
log-retornos en lugar de precios absolutos (modo recomendado).
"""
import numpy as np
from sklearn.preprocessing import MinMaxScaler


class DataPreprocessor:
    def __init__(self, sequence_length: int = 60, train_split: float = 0.8,
                 mode: str = "return"):
        """
        Args:
            sequence_length: ventana temporal (días de entrada)
            train_split: proporción para entrenamiento (0-1)
            mode: "return" -> modela log-retornos (recomendado)
                  "price"  -> modela precio absoluto (comportamiento antiguo)
        """
        self.sequence_length = sequence_length
        self.train_split = train_split
        self.mode = mode
        # los retornos pueden ser negativos -> escala (-1, 1)
        rng = (-1, 1) if mode == "return" else (0, 1)
        self.scaler = MinMaxScaler(feature_range=rng)
        self._is_fitted = False

        # almacenes para reconstrucción/baseline
        self.close_prices = None
        self.base_prices = {"train": None, "test": None}    # precio en t-1
        self.actual_prices = {"train": None, "test": None}  # precio real en t

    def prepare_data(self, data, feature_column: str = "Close"):
        close = data[feature_column].values.astype(float).reshape(-1, 1)
        self.close_prices = close.flatten()

        if self.mode == "return":
            series = np.log(close[1:] / close[:-1])  # log-retornos [N-1, 1]
            base = close[:-1].flatten()              # precio en t-1
            actual = close[1:].flatten()             # precio en t
        else:
            series = close
            base = close.flatten()
            actual = close.flatten()

        # ── FIT del scaler SOLO con la porción de entrenamiento (sin leakage) ──
        split_series = int(len(series) * self.train_split)
        self.scaler.fit(series[:split_series])
        scaled = self.scaler.transform(series)
        self._is_fitted = True

        print("🔧 Preprocesando datos...")
        print(f"   Modo: {self.mode}  |  Registros: {len(close)}")
        print(f"   Rango precio: ${close.min():.2f} - ${close.max():.2f}")
        print(f"   Ventana temporal: {self.sequence_length} días")

        # ── Secuencias con ventana deslizante ──
        X, y, idx = self._create_sequences(scaled)
        base_seq, actual_seq = base[idx], actual[idx]

        # ── Split train/test a nivel de muestras ──
        split_idx = int(len(X) * self.train_split)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        self.base_prices = {"train": base_seq[:split_idx], "test": base_seq[split_idx:]}
        self.actual_prices = {"train": actual_seq[:split_idx], "test": actual_seq[split_idx:]}

        print(f"   Train: {len(X_train)} secuencias | Test: {len(X_test)} secuencias")
        print(f"   Shape X: {X_train.shape} (muestras, timesteps, features)")
        return X_train, X_test, y_train, y_test

    def _create_sequences(self, scaled: np.ndarray):
        X, y, idx = [], [], []
        for i in range(self.sequence_length, len(scaled)):
            X.append(scaled[i - self.sequence_length:i, 0])
            y.append(scaled[i, 0])
            idx.append(i)
        X = np.array(X).reshape(len(X), self.sequence_length, 1)
        return X, np.array(y), np.array(idx)

    # ── Utilidades de inversión / reconstrucción ──
    def inverse_scale(self, scaled_values) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Scaler no ajustado. Ejecuta prepare_data primero.")
        arr = np.array(scaled_values, dtype=float).reshape(-1, 1)
        return self.scaler.inverse_transform(arr).flatten()

    def reconstruct_prices(self, scaled_pred, which: str = "test") -> np.ndarray:
        """Convierte la salida del modelo a precios en USD."""
        vals = self.inverse_scale(scaled_pred)
        if self.mode == "return":
            base = self.base_prices[which][:len(vals)]
            return base * np.exp(vals)        # precio = precio_ayer * e^(retorno)
        return vals

    def real_prices(self, which: str = "test") -> np.ndarray:
        return self.actual_prices[which]

    def baseline_prices(self, which: str = "test") -> np.ndarray:
        """Predictor ingenuo: 'mañana = hoy' (precio de t-1)."""
        return self.base_prices[which]

    def get_last_sequence(self, data, feature_column: str = "Close") -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Scaler no ajustado. Ejecuta prepare_data primero.")
        close = data[feature_column].values.astype(float).reshape(-1, 1)
        series = np.log(close[1:] / close[:-1]) if self.mode == "return" else close
        scaled = self.scaler.transform(series)
        return scaled[-self.sequence_length:, 0]

    @property
    def last_price(self) -> float:
        return float(self.close_prices[-1])