# Dashboard de Vendas com Previsão de Demanda

Dashboard de vendas de um e-commerce, com KPIs, gráficos, filtros e um modelo de machine learning que prevê a receita diária dos próximos 14 dias.

Os dados são **sintéticos, gerados para demonstração** — não correspondem a nenhuma empresa real. O gerador está em `src/generate_data.py` e o CSV gerado vai junto no repositório em `data/sales.csv` (730 dias, de 2024-01-01 a 2025-12-30).

## O que faz

- **KPIs**: receita total, ticket médio, total de pedidos e crescimento dos últimos 30 dias vs. os 30 anteriores.
- **Gráficos**: receita por dia e por mês, por categoria, por região, por canal (pizza) e top produtos.
- **Filtros**: período, categoria e região, na barra lateral.
- **Tabela de dados**: todas as vendas do período filtrado.
- **Previsão**: receita diária dos próximos 14 dias, com métricas do modelo e gráfico de previsto vs. real no período de teste.

## Como funciona o modelo

Modelo: **RandomForestRegressor** (scikit-learn), treinado na receita diária, com split cronológico — 80% para treino e 20% para teste, sem embaralhar a série.

Features: dia da semana, mês, sazonalidade anual (seno/cosseno do dia do ano), fim de semana, dia de promoção, tendência, receita de 1, 7 e 14 dias atrás e médias móveis de 7 e 14 dias.

Por que RandomForest e não regressão linear? A receita tem sazonalidade, tendência e efeitos não lineares (fim de semana e promoções). A floresta captura essas interações sem exigir que a série seja estacionária, e é robusta a outliers. A previsão dos próximos 14 dias é recursiva: a cada dia previsto, os lags e a média móvel passam a usar os valores previstos.

As métricas (MAE, RMSE e R²) aparecem no próprio dashboard, na seção de previsão.

## Tecnologias

- **Python 3.12**
- **Streamlit** — interface do dashboard
- **pandas** — carregamento, limpeza e agregação dos dados
- **scikit-learn** — modelo de previsão (RandomForestRegressor)
- **Plotly** — gráficos interativos
- **pytest** — testes automatizados

Créditos: [pandas](https://github.com/pandas-dev/pandas) e [scikit-learn](https://github.com/scikit-learn/scikit-learn).

## Como rodar localmente

```bash
# 1. Criar e ativar o ambiente virtual
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2. Instalar dependências
pip install -r requirements.txt

# 3. (Opcional) regenerar os dados sintéticos
python -m src.generate_data

# 4. Subir o dashboard
streamlit run app.py
```

Acesse: http://localhost:8501

### Com Docker

```bash
docker compose up --build
# ou: docker build -t vendas-dashboard . && docker run -p 8501:8501 vendas-dashboard
```

## Testes

```bash
pytest -v
```

Os testes cobrem: carregamento dos dados, cálculo de KPIs, agregações por categoria, treino do modelo, formato da previsão e validação de que as métricas são números finitos.

Há também uma análise exploratória em formato de script em `notebooks/exploratory.py`:

```bash
python notebooks/exploratory.py
```

## Estrutura

```
.
├── app.py                  # App Streamlit (KPIs, gráficos, filtros, previsão)
├── data/
│   └── sales.csv           # Dataset sintético (730 dias)
├── src/
│   ├── data_loader.py      # Carregamento e limpeza dos dados
│   ├── analysis.py         # KPIs e agregações
│   ├── model.py            # Features, treino e previsão (RandomForest)
│   └── generate_data.py    # Gerador do dataset sintético
├── notebooks/
│   └── exploratory.py      # Análise exploratória em script
├── tests/
│   └── test_dashboard.py   # Testes com pytest
├── requirements.txt
├── Dockerfile
└── .github/workflows/ci.yml
```

## Licença

MIT — veja o arquivo [LICENSE](LICENSE).
