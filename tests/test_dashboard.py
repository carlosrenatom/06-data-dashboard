"""Testes do dashboard: dados, KPIs, agregações e modelo."""
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis import (
    compute_kpis,
    growth_vs_previous,
    revenue_by_category,
    top_products,
)
from src.data_loader import daily_revenue, load_sales
from src.model import forecast_next_days, train_model


@pytest.fixture(scope="module")
def df():
    return load_sales()


def test_load_sales_columns_and_types(df):
    assert not df.empty
    assert {"data", "produto", "categoria", "regiao", "canal", "receita"}.issubset(df.columns)
    assert pd.api.types.is_datetime64_any_dtype(df["data"])
    assert (df["quantidade"] > 0).all()
    assert (df["receita"] >= 0).all()
    # Pelo menos 365 dias de dados
    assert (df["data"].max() - df["data"].min()).days >= 364


def test_compute_kpis(df):
    kpis = compute_kpis(df)
    assert kpis["receita_total"] == pytest.approx(float(df["receita"].sum()))
    assert kpis["total_pedidos"] == len(df)
    assert kpis["ticket_medio"] == pytest.approx(kpis["receita_total"] / len(df))
    assert kpis["quantidade_total"] == int(df["quantidade"].sum())


def test_compute_kpis_empty():
    kpis = compute_kpis(pd.DataFrame())
    assert kpis["receita_total"] == 0.0
    assert kpis["total_pedidos"] == 0
    assert kpis["ticket_medio"] == 0.0


def test_revenue_by_category_sums_to_total(df):
    by_cat = revenue_by_category(df)
    assert float(by_cat["receita"].sum()) == pytest.approx(float(df["receita"].sum()))
    assert by_cat["receita"].is_monotonic_decreasing


def test_top_products(df):
    top = top_products(df, 5)
    assert len(top) == 5
    assert float(top.iloc[0]["receita"]) >= float(top.iloc[-1]["receita"])


def test_growth_is_finite_or_none(df):
    growth = growth_vs_previous(df)
    assert growth is None or math.isfinite(growth)


def test_daily_revenue(df):
    daily = daily_revenue(df)
    assert float(daily["receita"].sum()) == pytest.approx(float(df["receita"].sum()))
    assert daily["data"].is_monotonic_increasing


def test_train_model_metrics_are_finite(df):
    daily = daily_revenue(df)
    _, metrics, test_out = train_model(daily)
    for key in ("mae", "rmse", "r2"):
        assert key in metrics
        assert math.isfinite(metrics[key])
    assert metrics["mae"] >= 0
    assert metrics["rmse"] >= metrics["mae"]
    assert not test_out.empty
    assert set(test_out.columns) == {"data", "receita", "previsto"}
    assert test_out["previsto"].notna().all()


def test_forecast_next_days_shape(df):
    daily = daily_revenue(df)
    model, _, _ = train_model(daily)
    forecast = forecast_next_days(daily, model, days=14)
    assert len(forecast) == 14
    assert set(forecast.columns) == {"data", "receita_prevista"}
    assert (forecast["receita_prevista"] >= 0).all()
    assert forecast["receita_prevista"].notna().all()
    assert forecast["data"].min() > daily["data"].max()
