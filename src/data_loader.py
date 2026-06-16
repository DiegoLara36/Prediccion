"""
Módulo de carga de datos financieros.
Descarga datos históricos de Yahoo Finance usando yfinance.
"""
import os
import pandas as pd
import yfinance as yf
from config import DATA_DIR


def download_stock_data(ticker: str, start_date: str, end_date: str, save: bool = True) -> pd.DataFrame:
    """Descarga datos históricos de una acción desde Yahoo Finance."""
    print(f"📊 Descargando datos de {ticker} ({start_date} a {end_date})...")

    data = yf.download(ticker, start=start_date, end=end_date, progress=False)

    if data.empty:
        raise ValueError(f"❌ No se encontraron datos para el ticker '{ticker}'")

    # Aplanar columnas multi-nivel si existen
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    if save:
        filepath = os.path.join(DATA_DIR, f"{ticker.replace('^', '')}.csv")
        data.to_csv(filepath)
        print(f"💾 Datos guardados en {filepath}")

    print(f"✅ {len(data)} registros descargados para {ticker}")
    return data


def load_stock_data(ticker: str) -> pd.DataFrame | None:
    """Carga datos de una acción desde CSV local."""
    filepath = os.path.join(DATA_DIR, f"{ticker.replace('^', '')}.csv")

    if os.path.exists(filepath):
        print(f"📂 Cargando datos locales de {ticker}...")
        data = pd.read_csv(filepath, index_col=0, parse_dates=True)
        print(f"✅ {len(data)} registros cargados")
        return data

    print(f"⚠️ No se encontraron datos locales para {ticker}")
    return None


def get_stock_data(ticker: str, start_date: str, end_date: str, force_download: bool = False) -> pd.DataFrame:
    """Obtiene datos: primero del cache local, si no, descarga de Yahoo Finance."""
    if not force_download:
        data = load_stock_data(ticker)
        if data is not None:
            return data

    return download_stock_data(ticker, start_date, end_date)