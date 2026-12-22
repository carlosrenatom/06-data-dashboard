"""KPIs e agregações do dashboard de vendas."""
import pandas as pd


def compute_kpis(df):
    """Calcula os KPIs principais de um DataFrame de vendas filtrado."""
    if df.empty:
        return {
            "receita_total": 0.0,
            "total_pedidos": 0,
            "ticket_medio": 0.0,
            "quantidade_total": 0,
        }
    receita = float(df["receita"].sum())
    pedidos = int(len(df))
    return {
        "receita_total": receita,
        "total_pedidos": pedidos,
        "ticket_medio": receita / pedidos if pedidos else 0.0,
        "quantidade_total": int(df["quantidade"].sum()),
    }


def growth_vs_previous(df, days=30):
    """Crescimento da receita dos últimos `days` dias vs. os `days` anteriores.

    Retorna a variação percentual (float) ou None quando não há período anterior.
    """
    if df.empty:
        return None
    daily = df.groupby("data", as_index=False)["receita"].sum().sort_values("data")
    end = daily["data"].max()
    recent = daily[daily["data"] > end - pd.Timedelta(days=days)]["receita"].sum()
    previous = daily[
        (daily["data"] <= end - pd.Timedelta(days=days))
        & (daily["data"] > end - pd.Timedelta(days=2 * days))
    ]["receita"].sum()
    if previous == 0:
        return None
    return float((recent - previous) / previous * 100)


def revenue_by_category(df):
    """Receita total por categoria, ordenada do maior para o menor."""
    if df.empty:
        return pd.DataFrame(columns=["categoria", "receita"])
    out = df.groupby("categoria", as_index=False)["receita"].sum()
    return out.sort_values("receita", ascending=False).reset_index(drop=True)


def revenue_by_region(df):
    """Receita total por região, ordenada do maior para o menor."""
    if df.empty:
        return pd.DataFrame(columns=["regiao", "receita"])
    out = df.groupby("regiao", as_index=False)["receita"].sum()
    return out.sort_values("receita", ascending=False).reset_index(drop=True)


def revenue_by_channel(df):
    """Receita total por canal, ordenada do maior para o menor."""
    if df.empty:
        return pd.DataFrame(columns=["canal", "receita"])
    out = df.groupby("canal", as_index=False)["receita"].sum()
    return out.sort_values("receita", ascending=False).reset_index(drop=True)


def top_products(df, n=10):
    """Top N produtos por receita."""
    if df.empty:
        return pd.DataFrame(columns=["produto", "receita", "quantidade"])
    out = (
        df.groupby("produto", as_index=False)
        .agg(receita=("receita", "sum"), quantidade=("quantidade", "sum"))
        .sort_values("receita", ascending=False)
        .head(n)
    )
    return out.reset_index(drop=True)


def monthly_revenue(df):
    """Receita mensal (série temporal por mês)."""
    if df.empty:
        return pd.DataFrame(columns=["mes", "receita"])
    tmp = df.copy()
    tmp["mes"] = tmp["data"].dt.to_period("M").dt.to_timestamp()
    out = tmp.groupby("mes", as_index=False)["receita"].sum()
    return out.sort_values("mes").reset_index(drop=True)
