"""
Módulo de visualización de resultados.
Genera gráficas de precios, predicciones, métricas y proyecciones.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from config import RESULTS_DIR

# Estilo oscuro profesional
plt.style.use('dark_background')
COLORS = {
    'real': '#00D4FF',        # Cyan brillante
    'predicted': '#FF6B35',   # Naranja
    'future': '#FFD700',      # Dorado
    'train_loss': '#00D4FF',
    'val_loss': '#FF6B35',
    'grid': '#333333',
    'bg': '#0D1117',
    'panel': '#161B22',
}


def plot_training_history(history, ticker: str, save: bool = True):
    """
    Grafica las curvas de pérdida durante el entrenamiento.
    
    Args:
        history: History del entrenamiento de Keras
        ticker: Símbolo de la acción
        save: Si True, guarda la imagen
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor(COLORS['bg'])
    
    epochs = range(1, len(history.history['loss']) + 1)
    
    # Loss
    ax1.set_facecolor(COLORS['panel'])
    ax1.plot(epochs, history.history['loss'], color=COLORS['train_loss'],
             linewidth=2, label='Train Loss', alpha=0.9)
    ax1.plot(epochs, history.history['val_loss'], color=COLORS['val_loss'],
             linewidth=2, label='Val Loss', alpha=0.9)
    ax1.fill_between(epochs, history.history['loss'], alpha=0.1, color=COLORS['train_loss'])
    ax1.fill_between(epochs, history.history['val_loss'], alpha=0.1, color=COLORS['val_loss'])
    ax1.set_title(f'📉 Pérdida (MSE) — {ticker}', fontsize=14, fontweight='bold', pad=15)
    ax1.set_xlabel('Época', fontsize=11)
    ax1.set_ylabel('Loss (MSE)', fontsize=11)
    ax1.legend(fontsize=10, framealpha=0.3)
    ax1.grid(True, alpha=0.2, color=COLORS['grid'])
    
    # MAE
    ax2.set_facecolor(COLORS['panel'])
    ax2.plot(epochs, history.history['mae'], color=COLORS['train_loss'],
             linewidth=2, label='Train MAE', alpha=0.9)
    ax2.plot(epochs, history.history['val_mae'], color=COLORS['val_loss'],
             linewidth=2, label='Val MAE', alpha=0.9)
    ax2.fill_between(epochs, history.history['mae'], alpha=0.1, color=COLORS['train_loss'])
    ax2.fill_between(epochs, history.history['val_mae'], alpha=0.1, color=COLORS['val_loss'])
    ax2.set_title(f'📊 Error Absoluto Medio — {ticker}', fontsize=14, fontweight='bold', pad=15)
    ax2.set_xlabel('Época', fontsize=11)
    ax2.set_ylabel('MAE', fontsize=11)
    ax2.legend(fontsize=10, framealpha=0.3)
    ax2.grid(True, alpha=0.2, color=COLORS['grid'])
    
    plt.tight_layout(pad=3)
    
    if save:
        filepath = os.path.join(RESULTS_DIR, f"{ticker.replace('^', '')}_training.png")
        fig.savefig(filepath, dpi=150, bbox_inches='tight', facecolor=COLORS['bg'])
        print(f"📊 Gráfica de entrenamiento guardada en {filepath}")
    
    plt.show()
    return fig


def plot_predictions(dates_test, y_real, y_pred, ticker: str, 
                     metrics: dict = None, save: bool = True):
    """
    Grafica precio real vs predicción del modelo.
    
    Args:
        dates_test: Fechas del período de test
        y_real: Precios reales
        y_pred: Precios predichos
        ticker: Símbolo de la acción
        metrics: Dict con métricas (RMSE, MAE, R²)
        save: Si True, guarda la imagen
    """
    fig, ax = plt.subplots(figsize=(18, 8))
    fig.patch.set_facecolor(COLORS['bg'])
    ax.set_facecolor(COLORS['panel'])
    
    ax.plot(dates_test, y_real, color=COLORS['real'], linewidth=2,
            label='Precio Real', alpha=0.9)
    ax.plot(dates_test, y_pred, color=COLORS['predicted'], linewidth=2,
            label='Predicción LSTM', linestyle='--', alpha=0.9)
    
    # Área entre las curvas
    ax.fill_between(dates_test, y_real, y_pred, alpha=0.1, color=COLORS['predicted'])
    
    # Métricas en el gráfico
    if metrics:
        metrics_text = (
            f"RMSE: ${metrics['RMSE']:.2f}\n"
            f"MAE: ${metrics['MAE']:.2f}\n"
            f"R²: {metrics['R²']:.4f}\n"
            f"MAPE: {metrics['MAPE']:.2f}%"
        )
        ax.text(0.02, 0.97, metrics_text, transform=ax.transAxes,
                fontsize=11, verticalalignment='top',
                bbox=dict(boxstyle='round,pad=0.8', facecolor=COLORS['panel'],
                         edgecolor=COLORS['real'], alpha=0.9),
                fontfamily='monospace', color='white')
    
    ax.set_title(f'🧠 Predicción LSTM vs Precio Real — {ticker}',
                fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Fecha', fontsize=12)
    ax.set_ylabel('Precio (USD)', fontsize=12)
    ax.legend(fontsize=12, loc='upper right', framealpha=0.3)
    ax.grid(True, alpha=0.2, color=COLORS['grid'])
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=45)
    
    plt.tight_layout(pad=2)
    
    if save:
        filepath = os.path.join(RESULTS_DIR, f"{ticker.replace('^', '')}_predictions.png")
        fig.savefig(filepath, dpi=150, bbox_inches='tight', facecolor=COLORS['bg'])
        print(f"📈 Gráfica de predicciones guardada en {filepath}")
    
    plt.show()
    return fig


def plot_future_projection(dates_historical, prices_historical,
                           future_prices, ticker: str, 
                           future_days: int = 30, save: bool = True):
    """
    Grafica el precio histórico + proyección futura.
    
    Args:
        dates_historical: Fechas históricas (últimos N días para contexto)
        prices_historical: Precios históricos
        future_prices: Precios proyectados
        ticker: Símbolo de la acción
        future_days: Número de días proyectados
        save: Si True, guarda la imagen
    """
    fig, ax = plt.subplots(figsize=(18, 8))
    fig.patch.set_facecolor(COLORS['bg'])
    ax.set_facecolor(COLORS['panel'])
    
    # Generar fechas futuras (días hábiles)
    last_date = dates_historical[-1]
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), 
                                   periods=future_days)
    
    # Precio histórico (últimos 90 días para contexto)
    ax.plot(dates_historical, prices_historical, color=COLORS['real'],
            linewidth=2.5, label='Precio Histórico', alpha=0.9)
    
    # Línea de conexión
    connection_dates = [dates_historical[-1], future_dates[0]]
    connection_prices = [prices_historical[-1], future_prices[0]]
    ax.plot(connection_dates, connection_prices, color=COLORS['future'],
            linewidth=2, alpha=0.5, linestyle='--')
    
    # Proyección futura
    ax.plot(future_dates, future_prices, color=COLORS['future'],
            linewidth=2.5, label=f'Proyección ({future_days} días)',
            linestyle='-', marker='o', markersize=3, alpha=0.9)
    
    # Área de proyección
    ax.fill_between(future_dates, future_prices, 
                    future_prices.min() * 0.98, alpha=0.15, color=COLORS['future'])
    
    # Línea vertical separadora
    ax.axvline(x=dates_historical[-1], color='white', linestyle=':', 
               alpha=0.5, linewidth=1)
    ax.text(dates_historical[-1], ax.get_ylim()[1] * 0.98, ' HOY',
            fontsize=10, color='white', alpha=0.7, verticalalignment='top')
    
    # Info de proyección
    change = ((future_prices[-1] - prices_historical[-1]) / prices_historical[-1]) * 100
    color_change = '#00FF88' if change >= 0 else '#FF4444'
    info_text = (
        f"Precio actual: ${prices_historical[-1]:.2f}\n"
        f"Proyección {future_days}d: ${future_prices[-1]:.2f}\n"
        f"Cambio: {change:+.2f}%"
    )
    ax.text(0.98, 0.97, info_text, transform=ax.transAxes,
            fontsize=11, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round,pad=0.8', facecolor=COLORS['panel'],
                     edgecolor=color_change, alpha=0.9),
            fontfamily='monospace', color=color_change)
    
    ax.set_title(f'🔮 Proyección de Precio — {ticker}',
                fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Fecha', fontsize=12)
    ax.set_ylabel('Precio (USD)', fontsize=12)
    ax.legend(fontsize=12, loc='upper left', framealpha=0.3)
    ax.grid(True, alpha=0.2, color=COLORS['grid'])
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    plt.xticks(rotation=45)
    
    plt.tight_layout(pad=2)
    
    if save:
        filepath = os.path.join(RESULTS_DIR, f"{ticker.replace('^', '')}_projection.png")
        fig.savefig(filepath, dpi=150, bbox_inches='tight', facecolor=COLORS['bg'])
        print(f"🔮 Gráfica de proyección guardada en {filepath}")
    
    plt.show()
    return fig


def plot_full_analysis(data, dates_test, y_real, y_pred, 
                       future_prices, ticker: str, metrics: dict,
                       future_days: int = 30, save: bool = True):
    """
    Genera un panel completo con todos los análisis.
    
    Args:
        data: DataFrame con todos los datos históricos
        dates_test: Fechas del test set
        y_real, y_pred: Precios reales y predichos del test
        future_prices: Precios futuros proyectados
        ticker: Símbolo de la acción
        metrics: Dict con métricas
        future_days: Días proyectados
        save: Si True, guarda la imagen
    """
    fig = plt.figure(figsize=(20, 12))
    fig.patch.set_facecolor(COLORS['bg'])
    fig.suptitle(f'📊 Análisis Completo LSTM — {ticker}', 
                fontsize=20, fontweight='bold', color='white', y=0.98)
    
    # Grid de subplots
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.25)
    
    # 1. Precio histórico completo
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(COLORS['panel'])
    ax1.plot(data.index, data['Close'], color=COLORS['real'], linewidth=1.5, alpha=0.9)
    ax1.set_title('Precio Histórico', fontsize=13, fontweight='bold', pad=10)
    ax1.set_ylabel('Precio (USD)')
    ax1.grid(True, alpha=0.2, color=COLORS['grid'])
    ax1.tick_params(axis='x', rotation=45)
    
    # 2. Predicción vs Real
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(COLORS['panel'])
    ax2.plot(dates_test, y_real, color=COLORS['real'], linewidth=1.5, label='Real')
    ax2.plot(dates_test, y_pred, color=COLORS['predicted'], linewidth=1.5, 
             label='Predicción', linestyle='--')
    ax2.set_title('Real vs Predicción', fontsize=13, fontweight='bold', pad=10)
    ax2.set_ylabel('Precio (USD)')
    ax2.legend(fontsize=9, framealpha=0.3)
    ax2.grid(True, alpha=0.2, color=COLORS['grid'])
    ax2.tick_params(axis='x', rotation=45)
    
    # 3. Proyección futura
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor(COLORS['panel'])
    last_date = data.index[-1]
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1),
                                   periods=future_days)
    context_days = min(90, len(data))
    ax3.plot(data.index[-context_days:], data['Close'].values[-context_days:],
             color=COLORS['real'], linewidth=1.5, label='Histórico')
    ax3.plot(future_dates, future_prices, color=COLORS['future'],
             linewidth=2, label='Proyección', marker='o', markersize=2)
    ax3.axvline(x=last_date, color='white', linestyle=':', alpha=0.4)
    ax3.set_title(f'Proyección {future_days} Días', fontsize=13, fontweight='bold', pad=10)
    ax3.set_ylabel('Precio (USD)')
    ax3.legend(fontsize=9, framealpha=0.3)
    ax3.grid(True, alpha=0.2, color=COLORS['grid'])
    ax3.tick_params(axis='x', rotation=45)
    
    # 4. Panel de métricas
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor(COLORS['panel'])
    ax4.axis('off')
    
    metrics_display = [
        ('RMSE', f"${metrics['RMSE']:.2f}", COLORS['real']),
        ('MAE', f"${metrics['MAE']:.2f}", COLORS['predicted']),
        ('R²', f"{metrics['R²']:.4f}", COLORS['future']),
        ('MAPE', f"{metrics['MAPE']:.2f}%", '#00FF88'),
    ]
    
    ax4.text(0.5, 0.95, '📊 Métricas del Modelo', fontsize=15, fontweight='bold',
            ha='center', va='top', transform=ax4.transAxes, color='white')
    
    for i, (name, value, color) in enumerate(metrics_display):
        y_pos = 0.75 - i * 0.2
        ax4.text(0.3, y_pos, name, fontsize=16, fontweight='bold',
                ha='right', va='center', transform=ax4.transAxes, color=color)
        ax4.text(0.35, y_pos, value, fontsize=20, fontweight='bold',
                ha='left', va='center', transform=ax4.transAxes, color='white')
    
    if save:
        filepath = os.path.join(RESULTS_DIR, f"{ticker.replace('^', '')}_full_analysis.png")
        fig.savefig(filepath, dpi=150, bbox_inches='tight', facecolor=COLORS['bg'])
        print(f"📊 Análisis completo guardado en {filepath}")
    
    plt.show()
    return fig
