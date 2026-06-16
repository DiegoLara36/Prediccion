"""
Script principal para entrenar y predecir precios de acciones con LSTM (PyTorch).

Uso:
    python main.py                          # Ejecutar con config por defecto (AAPL)
    python main.py --ticker GOOGL           # Especificar ticker
    python main.py --ticker TSLA --epochs 100  # Personalizar parámetros
"""
import sys
import os

# ── Setup de rutas ANTES de cualquier import ──
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r'C:\pt_pkg')
os.add_dll_directory(r'C:\pt_pkg\torch\lib')

# IMPORTANTE: importar torch ANTES que numpy/pandas/sklearn para evitar conflicto de DLLs
import torch  # noqa: E402

import argparse
import numpy as np

import config
from src.data_loader import get_stock_data
from src.preprocessor import DataPreprocessor
from src.lstm_model import build_lstm_model, get_model_summary
from src.trainer import ModelTrainer
from src.visualizer import (
    plot_training_history,
    plot_predictions,
    plot_future_projection,
    plot_full_analysis
)


def parse_args():
    """Parsear argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(
        description='🧠 Modelo LSTM para Predicción de Acciones (PyTorch)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python main.py                           # AAPL por defecto
  python main.py --ticker GOOGL            # Google
  python main.py --ticker TSLA --epochs 100 --future-days 60
  python main.py --ticker ^IXIC            # Índice NASDAQ
        """
    )
    parser.add_argument('--ticker', type=str, default=config.TICKER,
                       help=f'Símbolo de la acción (default: {config.TICKER})')
    parser.add_argument('--start-date', type=str, default=config.START_DATE,
                       help=f'Fecha de inicio (default: {config.START_DATE})')
    parser.add_argument('--end-date', type=str, default=config.END_DATE,
                       help=f'Fecha de fin (default: {config.END_DATE})')
    parser.add_argument('--epochs', type=int, default=config.EPOCHS,
                       help=f'Número de épocas (default: {config.EPOCHS})')
    parser.add_argument('--batch-size', type=int, default=config.BATCH_SIZE,
                       help=f'Tamaño de batch (default: {config.BATCH_SIZE})')
    parser.add_argument('--sequence-length', type=int, default=config.SEQUENCE_LENGTH,
                       help=f'Ventana temporal en días (default: {config.SEQUENCE_LENGTH})')
    parser.add_argument('--future-days', type=int, default=config.FUTURE_DAYS,
                       help=f'Días a proyectar (default: {config.FUTURE_DAYS})')
    parser.add_argument('--force-download', action='store_true',
                       help='Forzar descarga de datos aunque existan localmente')
    parser.add_argument('--no-plot', action='store_true',
                       help='No mostrar gráficas (solo guardarlas)')
    
    return parser.parse_args()


def main():
    """Pipeline principal: descarga → preprocesamiento → entrenamiento → predicción."""
    args = parse_args()
    
    print("\n" + "═" * 60)
    print("🧠  MODELO LSTM DE PREDICCIÓN DE ACCIONES (PyTorch)")
    print("═" * 60)
    print(f"   Ticker:       {args.ticker}")
    print(f"   Período:      {args.start_date} → {args.end_date}")
    print(f"   Ventana:      {args.sequence_length} días")
    print(f"   Épocas:       {args.epochs}")
    print(f"   Proyección:   {args.future_days} días")
    print("═" * 60 + "\n")
    
    # ──────────────────────────────────────────────────────────
    # 1. CARGA DE DATOS
    # ──────────────────────────────────────────────────────────
    print("📌 PASO 1: Carga de datos\n")
    data = get_stock_data(
        ticker=args.ticker,
        start_date=args.start_date,
        end_date=args.end_date,
        force_download=args.force_download
    )
    print(f"   Período: {data.index[0].strftime('%Y-%m-%d')} → {data.index[-1].strftime('%Y-%m-%d')}")
    print(f"   Registros: {len(data)}")
    print(f"   Precio actual: ${data['Close'].iloc[-1]:.2f}\n")
    
    # ──────────────────────────────────────────────────────────
    # 2. PREPROCESAMIENTO
    # ──────────────────────────────────────────────────────────
    print("📌 PASO 2: Preprocesamiento\n")
    preprocessor = DataPreprocessor(
        sequence_length=args.sequence_length,
        train_split=config.TRAIN_SPLIT,
        mode=config.MODE,
    )
    X_train, X_test, y_train, y_test = preprocessor.prepare_data(
        data, feature_column=config.FEATURE_COLUMN
    )
    
    # ──────────────────────────────────────────────────────────
    # 3. CONSTRUCCIÓN DEL MODELO
    # ──────────────────────────────────────────────────────────
    print("\n📌 PASO 3: Construcción del modelo\n")
    model = build_lstm_model(
        sequence_length=args.sequence_length,
        lstm_units_1=config.LSTM_UNITS_1,
        lstm_units_2=config.LSTM_UNITS_2,
        dense_units=config.DENSE_UNITS,
        dropout_rate=config.DROPOUT_RATE,
        learning_rate=config.LEARNING_RATE
    )
    print(get_model_summary(model))
    
    # ──────────────────────────────────────────────────────────
    # 4. ENTRENAMIENTO
    # ──────────────────────────────────────────────────────────
    print("\n📌 PASO 4: Entrenamiento\n")
    trainer = ModelTrainer(model, ticker=args.ticker, learning_rate=config.LEARNING_RATE)
    history = trainer.train(
        X_train, y_train, X_test, y_test,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience_early=config.PATIENCE_EARLY_STOP,
        patience_lr=config.PATIENCE_REDUCE_LR
    )
    
    # ──────────────────────────────────────────────────────────
    # 5. EVALUACIÓN
    # ──────────────────────────────────────────────────────────
    print("\n📌 PASO 5: Evaluación\n")
    predictions, y_real, metrics = trainer.evaluate(X_test, preprocessor)
    
    # ──────────────────────────────────────────────────────────
    # 6. PROYECCIÓN FUTURA
    # ──────────────────────────────────────────────────────────
    print("\n📌 PASO 6: Proyección futura\n")
    last_sequence = preprocessor.get_last_sequence(data, config.FEATURE_COLUMN)
    future_prices, future_low, future_high = trainer.predict_future(
        last_sequence, preprocessor, days=args.future_days, n_samples=100
    )
    
    # ──────────────────────────────────────────────────────────
    # 7. VISUALIZACIÓN
    # ──────────────────────────────────────────────────────────
    print("\n📌 PASO 7: Generación de gráficas\n")
    
    import matplotlib
    if args.no_plot:
        matplotlib.use('Agg')
    
    # Fechas del test set
    split_idx = int(len(data) * config.TRAIN_SPLIT)
    dates_test = data.index[split_idx + args.sequence_length:]
    
    # Ajustar longitudes
    min_len = min(len(dates_test), len(y_real), len(predictions))
    dates_test = dates_test[:min_len]
    y_real = y_real[:min_len]
    predictions = predictions[:min_len]
    
    # Gráfica de entrenamiento
    plot_training_history(history, args.ticker, save=True)
    
    # Gráfica de predicciones
    plot_predictions(dates_test, y_real, predictions, args.ticker,
                    metrics=metrics, save=True)
    
    # Gráfica de proyección futura
    context_days = min(90, len(data))
    plot_future_projection(
        dates_historical=data.index[-context_days:],
        prices_historical=data['Close'].values[-context_days:],
        future_prices=future_prices,
        ticker=args.ticker,
        future_days=args.future_days,
        save=True
    )
    
    # Análisis completo
    plot_full_analysis(
        data=data,
        dates_test=dates_test,
        y_real=y_real,
        y_pred=predictions,
        future_prices=future_prices,
        ticker=args.ticker,
        metrics=metrics,
        future_days=args.future_days,
        save=True
    )
    
    # ──────────────────────────────────────────────────────────
    # RESUMEN FINAL
    # ──────────────────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("✅  PIPELINE COMPLETADO EXITOSAMENTE")
    print("═" * 60)
    print(f"   Ticker:         {args.ticker}")
    print(f"   RMSE:           ${metrics['RMSE']:.2f}")
    print(f"   MAE:            ${metrics['MAE']:.2f}")
    print(f"   R²:             {metrics['R²']:.4f}")
    print(f"   MAPE:           {metrics['MAPE']:.2f}%")
    print(f"   Proyección:     {args.future_days} días")
    print(f"   Precio final:   ${future_prices[-1]:.2f}")
    print(f"   Modelo en:      models/{args.ticker.replace('^', '')}_best.pth")
    print(f"   Gráficas en:    results/")
    print("═" * 60 + "\n")


if __name__ == "__main__":
    main()
