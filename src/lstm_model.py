"""
Módulo de definición del modelo LSTM para predicción de acciones.
Arquitectura: 2 capas LSTM + Dropout + Dense (PyTorch).
"""
import os
import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    """
    Modelo LSTM para predicción de precios de acciones.
    
    Arquitectura:
        Input (batch, seq_len, 1)
        → LSTM(128, return_sequences=True) → Dropout(0.2)
        → LSTM(64) → Dropout(0.2)
        → Linear(32, relu) → Linear(1)
    """
    
    def __init__(self, input_size=1, lstm_units_1=128, lstm_units_2=64,
                 dense_units=32, dropout_rate=0.2):
        super(LSTMModel, self).__init__()
        
        self.lstm1 = nn.LSTM(input_size, lstm_units_1, batch_first=True)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        self.lstm2 = nn.LSTM(lstm_units_1, lstm_units_2, batch_first=True)
        self.dropout2 = nn.Dropout(dropout_rate)
        
        self.fc1 = nn.Linear(lstm_units_2, dense_units)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(dense_units, 1)
    
    def forward(self, x):
        # Primera capa LSTM - captura patrones de largo plazo
        out, _ = self.lstm1(x)
        out = self.dropout1(out)
        
        # Segunda capa LSTM - refina representaciones
        out, _ = self.lstm2(out)
        out = self.dropout2(out)
        
        # Tomar solo la última salida temporal
        out = out[:, -1, :]
        
        # Capas densas
        out = self.relu(self.fc1(out))
        out = self.fc2(out)
        return out


def build_lstm_model(sequence_length=60, lstm_units_1=128, lstm_units_2=64,
                     dense_units=32, dropout_rate=0.2, learning_rate=0.001):
    """
    Construye el modelo LSTM para predicción de precios.
    
    Args:
        sequence_length: Longitud de la secuencia de entrada (no usado en PyTorch, incluido por compatibilidad)
        lstm_units_1: Unidades en la primera capa LSTM
        lstm_units_2: Unidades en la segunda capa LSTM
        dense_units: Unidades en la capa densa
        dropout_rate: Tasa de dropout para regularización
        learning_rate: Tasa de aprendizaje del optimizador Adam
    
    Returns:
        Modelo PyTorch
    """
    model = LSTMModel(
        input_size=1,
        lstm_units_1=lstm_units_1,
        lstm_units_2=lstm_units_2,
        dense_units=dense_units,
        dropout_rate=dropout_rate
    )
    return model


def get_model_summary(model):
    """Retorna el resumen del modelo como string."""
    lines = []
    lines.append("=" * 60)
    lines.append(f"{'Layer':<30} {'Output Shape':<20} {'Params':<10}")
    lines.append("=" * 60)
    
    total_params = 0
    for name, param in model.named_parameters():
        total_params += param.numel()
        lines.append(f"{name:<30} {str(list(param.shape)):<20} {param.numel():<10}")
    
    lines.append("=" * 60)
    lines.append(f"Total parámetros: {total_params:,}")
    lines.append(f"Tamaño estimado: {total_params * 4 / 1024:.1f} KB")
    lines.append("=" * 60)
    
    return "\n".join(lines)


def save_model(model, filepath):
    """Guarda el modelo PyTorch."""
    torch.save(model.state_dict(), filepath)
    print(f"💾 Modelo guardado en {filepath}")


def load_trained_model(filepath, **kwargs):
    """Carga un modelo previamente entrenado."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"No se encontró el modelo en {filepath}")
    
    model = LSTMModel(**kwargs)
    model.load_state_dict(torch.load(filepath, weights_only=True))
    model.eval()
    print(f"📂 Modelo cargado desde {filepath}")
    return model
