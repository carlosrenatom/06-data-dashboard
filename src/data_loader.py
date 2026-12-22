"""Carregamento e limpeza dos dados de vendas."""
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {
    "data",
    "produto",
    "categoria",
    "regiao",
    "canal",
    "quantidade",
    "preco_unitario",
    "receita",
}


def load_sales(path=None):
    """Carrega data/sales.csv e devolve um DataFrame limpo e tipado."""
    if path is None:
        path = Path(__file__).resolve().parent.parent / "data" / "sales.csv"
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Colunas ausentes no CSV: {sorted(missing)}")
    df["data"] = pd.to_datetime(df["data"])
    df = df.dropna(subset=["data", "produto", "categoria", "receita"])
    df = df[df["quantidade"] > 0]
    df = df[df["receita"] >= 0]
    return df.sort_values("data").reset_index(drop=True)


def daily_revenue(df):
    """Receita diária agregada, com a coluna 'data' como data."""
    daily = df.groupby("data", as_index=False)["receita"].sum()
    return daily.sort_values("data").reset_index(drop=True)
