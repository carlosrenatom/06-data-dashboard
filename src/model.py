"""Modelo de previsão de receita diária com scikit-learn.

Modelo escolhido: RandomForestRegressor.
Justificativa: a receita diária tem sazonalidade (dia da semana, época do
ano), tendência e efeitos não lineares (fim de semana, promoções). Uma
floresta aleatória captura essas interações sem exigir que a série seja
estacionária, como um modelo linear exigiria, e é robusta a outliers.
Um LinearRegression serviria como baseline, mas tende a subestimar os
picos de fim de semana/promoção.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def make_features(daily):
    """Cria features de calendário e de defasagem a partir da receita diária.

    `daily` precisa ter as colunas `data` (datetime) e `receita` (float).
    """
    df = daily.sort_values("data").copy().reset_index(drop=True)
    df["dia_semana"] = df["data"].dt.day_of_week
    df["mes"] = df["data"].dt.month
    df["dia_ano"] = df["data"].dt.day_of_year
    df["sen_ano"] = np.sin(2 * np.pi * df["dia_ano"] / 365.0)
    df["cos_ano"] = np.cos(2 * np.pi * df["dia_ano"] / 365.0)
    df["fim_semana"] = (df["dia_semana"] >= 5).astype(int)
    df["promocao"] = df["data"].dt.day.isin([10, 25]).astype(int)
    df["tendencia"] = np.arange(len(df))
    df["lag_1"] = df["receita"].shift(1)
    df["lag_7"] = df["receita"].shift(7)
    df["lag_14"] = df["receita"].shift(14)
    df["media_7d"] = df["receita"].shift(1).rolling(7).mean()
    df["media_14d"] = df["receita"].shift(1).rolling(14).mean()
    return df


FEATURES = [
    "dia_semana",
    "mes",
    "sen_ano",
    "cos_ano",
    "fim_semana",
    "promocao",
    "tendencia",
    "lag_1",
    "lag_7",
    "lag_14",
    "media_7d",
    "media_14d",
]


def train_model(daily, test_size=0.2, random_state=42):
    """Treina o modelo com split cronológico (sem embaralhar a série).

    Retorna (modelo, métricas, df_teste_com_previsao).
    """
    df = make_features(daily).dropna().reset_index(drop=True)
    if len(df) < 50:
        raise ValueError("Série muito curta para treinar o modelo (mínimo 50 dias).")
    split = int(len(df) * (1 - test_size))
    train, test = df.iloc[:split], df.iloc[split:]
    model = RandomForestRegressor(
        n_estimators=200, max_depth=12, random_state=random_state, n_jobs=-1
    )
    model.fit(train[FEATURES], train["receita"])
    pred = model.predict(test[FEATURES])
    metrics = {
        "mae": float(mean_absolute_error(test["receita"], pred)),
        "rmse": float(mean_squared_error(test["receita"], pred) ** 0.5),
        "r2": float(r2_score(test["receita"], pred)),
    }
    test_out = test[["data", "receita"]].copy()
    test_out["previsto"] = pred
    return model, metrics, test_out


def forecast_next_days(daily, model, days=14):
    """Prevê a receita dos próximos `days` dias, de forma recursiva.

    A cada dia previsto, os lags e a média móvel passam a usar os valores
    previstos, como aconteceria numa previsão real sem os dados futuros.
    """
    df = make_features(daily).dropna().reset_index(drop=True)
    history = list(daily.sort_values("data")["receita"].astype(float))
    last_date = pd.to_datetime(daily["data"].max())
    last_index = len(daily)
    rows = []
    for i in range(1, days + 1):
        date = last_date + pd.Timedelta(days=i)
        feats = {
            "dia_semana": date.day_of_week,
            "mes": date.month,
            "sen_ano": float(np.sin(2 * np.pi * date.day_of_year / 365.0)),
            "cos_ano": float(np.cos(2 * np.pi * date.day_of_year / 365.0)),
            "fim_semana": int(date.day_of_week >= 5),
            "promocao": int(date.day in (10, 25)),
            "tendencia": last_index + i - 1,
            "lag_1": history[-1],
            "lag_7": history[-7],
            "lag_14": history[-14],
            "media_7d": float(np.mean(history[-7:])),
            "media_14d": float(np.mean(history[-14:])),
        }
        pred = float(model.predict(pd.DataFrame([feats])[FEATURES])[0])
        pred = max(pred, 0.0)
        history.append(pred)
        rows.append({"data": date, "receita_prevista": pred})
    return pd.DataFrame(rows)
