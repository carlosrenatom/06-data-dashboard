"""Dashboard de Vendas com Previsão de Demanda (Streamlit + pandas + scikit-learn)."""
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.analysis import (
    compute_kpis,
    growth_vs_previous,
    monthly_revenue,
    revenue_by_category,
    revenue_by_channel,
    revenue_by_region,
    top_products,
)
from src.data_loader import daily_revenue, load_sales
from src.model import forecast_next_days, train_model

st.set_page_config(page_title="Dashboard de Vendas", layout="wide")
st.title("Dashboard de Vendas com Previsão de Demanda")
st.caption("Análise de vendas de um e-commerce — dados sintéticos de exemplo.")


@st.cache_data
def load_data():
    return load_sales()


@st.cache_resource
def train_cached(_daily):
    return train_model(_daily)


df = load_data()

# --- Filtros ---
st.sidebar.header("Filtros")
min_date = df["data"].min().date()
max_date = df["data"].max().date()
start, end = st.sidebar.date_input(
    "Período", value=(min_date, max_date), min_value=min_date, max_value=max_date
)
categorias = st.sidebar.multiselect(
    "Categoria", sorted(df["categoria"].unique()), default=sorted(df["categoria"].unique())
)
regioes = st.sidebar.multiselect(
    "Região", sorted(df["regiao"].unique()), default=sorted(df["regiao"].unique())
)

filtered = df[
    (df["data"].dt.date >= start)
    & (df["data"].dt.date <= end)
    & (df["categoria"].isin(categorias))
    & (df["regiao"].isin(regioes))
]

# --- KPIs ---
kpis = compute_kpis(filtered)
growth = growth_vs_previous(filtered)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Receita total", f"R$ {kpis['receita_total']:,.2f}")
c2.metric("Ticket médio", f"R$ {kpis['ticket_medio']:,.2f}")
c3.metric("Total de pedidos", f"{kpis['total_pedidos']:,}")
c4.metric(
    "Crescimento (30d vs 30d anteriores)",
    f"{growth:+.1f}%" if growth is not None else "—",
)

# --- Gráficos ---
st.subheader("Receita por dia")
daily = filtered.groupby("data", as_index=False)["receita"].sum()
st.plotly_chart(
    px.line(daily, x="data", y="receita", title="Receita diária"),
    use_container_width=True,
)

col_a, col_b = st.columns(2)
with col_a:
    st.subheader("Receita por categoria")
    st.plotly_chart(
        px.bar(revenue_by_category(filtered), x="categoria", y="receita"),
        use_container_width=True,
    )
    st.subheader("Receita por região")
    st.plotly_chart(
        px.bar(revenue_by_region(filtered), x="regiao", y="receita"),
        use_container_width=True,
    )
with col_b:
    st.subheader("Receita por canal")
    st.plotly_chart(
        px.pie(revenue_by_channel(filtered), names="canal", values="receita"),
        use_container_width=True,
    )
    st.subheader("Receita mensal")
    st.plotly_chart(
        px.bar(monthly_revenue(filtered), x="mes", y="receita"),
        use_container_width=True,
    )

st.subheader("Top produtos")
st.dataframe(top_products(filtered), use_container_width=True)

st.subheader("Tabela de dados")
st.dataframe(filtered.sort_values("data", ascending=False), use_container_width=True)

# --- Previsão ---
st.header("Previsão de demanda — próximos 14 dias")
st.write(
    "Modelo RandomForestRegressor treinado na receita diária, com split "
    "cronológico (80% treino / 20% teste). Features: dia da semana, mês, "
    "sazonalidade anual, fim de semana, dia de promoção, tendência, receita "
    "de 1, 7 e 14 dias atrás e médias móveis de 7 e 14 dias."
)
daily_all = daily_revenue(df)
model, metrics, test_out = train_cached(daily_all)
m1, m2, m3 = st.columns(3)
m1.metric("MAE", f"R$ {metrics['mae']:,.2f}")
m2.metric("RMSE", f"R$ {metrics['rmse']:,.2f}")
m3.metric("R²", f"{metrics['r2']:.3f}")

st.subheader("Previsto vs real (período de teste)")
fig = px.line(test_out, x="data", y=["receita", "previsto"],
              labels={"value": "Receita (R$)", "variable": "Série"})
st.plotly_chart(fig, use_container_width=True)

forecast = forecast_next_days(daily_all, model, days=14)
st.subheader("Previsão dos próximos 14 dias")
st.plotly_chart(
    px.line(forecast, x="data", y="receita_prevista", title="Receita prevista"),
    use_container_width=True,
)
st.dataframe(forecast, use_container_width=True)
