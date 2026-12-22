"""Geração do dataset sintético de vendas (data/sales.csv).

Os dados são sintéticos, gerados apenas para demonstração do dashboard:
não correspondem a nenhuma empresa real. Cada linha é uma venda
agregada por dia, produto, região e canal.
"""
from pathlib import Path

import numpy as np
import pandas as pd

PRODUCTS = {
    "Eletrônicos": [("Smartphone X", 1899.0), ("Notebook Pro", 4299.0), ("Fone Bluetooth", 249.0)],
    "Vestuário": [("Camiseta Básica", 59.0), ("Calça Jeans", 149.0), ("Tênis Runner", 329.0)],
    "Casa e Decoração": [("Luminária LED", 129.0), ("Jogo de Panelas", 349.0), ("Cadeira Ergonômica", 899.0)],
    "Beleza": [("Sérum Facial", 89.0), ("Shampoo Premium", 49.0), ("Kit Maquiagem", 199.0)],
    "Esportes": [("Bola de Futebol", 119.0), ("Garrafa Térmica", 79.0), ("Tapete de Yoga", 159.0)],
}

REGIONS = ["Sudeste", "Sul", "Nordeste", "Centro-Oeste", "Norte"]
REGION_WEIGHTS = [0.42, 0.20, 0.18, 0.12, 0.08]
CHANNELS = ["Online", "Loja Física", "Marketplace"]
CHANNEL_WEIGHTS = [0.50, 0.30, 0.20]


def generate_sales(start="2024-01-01", days=730, seed=42):
    """Gera vendas sintéticas com tendência, sazonalidade e fim de semana."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, periods=days, freq="D")
    rows = []
    for i, date in enumerate(dates):
        trend = 1.0 + 0.0006 * i  # crescimento gradual ao longo do tempo
        seasonal = 1.0 + 0.25 * np.sin(2 * np.pi * date.day_of_year / 365.0)
        weekend = 1.25 if date.day_of_week >= 5 else 1.0
        promo = 1.4 if date.day in (10, 25) else 1.0  # dias de promoção
        base = trend * seasonal * weekend * promo
        for category, products in PRODUCTS.items():
            for product, price in products:
                # Nem todo produto vende todo dia em toda região/canal:
                # sorteia 1 combinação região/canal por produto/dia.
                region = rng.choice(REGIONS, p=REGION_WEIGHTS)
                channel = rng.choice(CHANNELS, p=CHANNEL_WEIGHTS)
                lam = 2.0 * base * (1.5 if category == "Eletrônicos" else 1.0)
                # Ruído moderado (normal com desvio de 25% da média) em vez de
                # Poisson puro: mantém a variabilidade realista sem engolir
                # o sinal de tendência/sazonalidade que o modelo precisa aprender.
                qty = int(max(0, round(rng.normal(lam, lam * 0.25))))
                if qty == 0:
                    continue
                unit_price = round(price * rng.uniform(0.92, 1.08), 2)
                rows.append(
                    {
                        "data": date.date().isoformat(),
                        "produto": product,
                        "categoria": category,
                        "regiao": region,
                        "canal": channel,
                        "quantidade": qty,
                        "preco_unitario": unit_price,
                        "receita": round(qty * unit_price, 2),
                    }
                )
    df = pd.DataFrame(rows)
    return df.sort_values(["data", "categoria", "produto"]).reset_index(drop=True)


def main():
    out = Path(__file__).resolve().parent.parent / "data" / "sales.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate_sales()
    df.to_csv(out, index=False)
    print(f"{len(df)} linhas geradas em {out}")
    print(df.head().to_string(index=False))
    print(f"Período: {df['data'].min()} a {df['data'].max()}")
    print(f"Receita total: R$ {df['receita'].sum():,.2f}")


if __name__ == "__main__":
    main()
