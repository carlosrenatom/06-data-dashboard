"""Análise exploratória em formato de script (equivalente a um notebook).

Rode com: python notebooks/exploratory.py
Mostra um resumo dos dados, as top categorias e as métricas do modelo.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis import compute_kpis, revenue_by_category, top_products
from src.data_loader import daily_revenue, load_sales
from src.model import train_model

df = load_sales()
print("Linhas:", len(df))
print("Período:", df["data"].min().date(), "a", df["data"].max().date())
print("KPIs:", compute_kpis(df))
print("\nReceita por categoria:")
print(revenue_by_category(df).to_string(index=False))
print("\nTop produtos:")
print(top_products(df, 5).to_string(index=False))

daily = daily_revenue(df)
_, metrics, _ = train_model(daily)
print("\nMétricas do modelo (teste):", metrics)
