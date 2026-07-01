# Trader Performance vs. Bitcoin Market Sentiment

An analysis of how Bitcoin's Fear/Greed Index relates to trader profitability, win rate, and behavior, using 211,224 real trade executions from 32 accounts on Hyperliquid (May 2023 – May 2025).

Built as a data science assignment for **Primetrade.ai**.

## Key Findings

- **Total realized PnL is highest during Fear ($3.36M) and Extreme Greed ($2.72M)**, lowest during Extreme Fear ($0.74M).
- **Win rate peaks at Extreme Greed (89.2%) and Fear (87.3%)**, and dips at Extreme Fear (76.2%) and Greed (76.9%) — a non-linear relationship with sentiment.
- The difference in average PnL between Extreme Greed and Extreme Fear is **statistically significant** (Welch's t-test, p = 0.0008).
- **Same-day correlation between sentiment score and daily PnL is weak** (r ≈ -0.10) — sentiment works as a regime-level signal, not a same-day timing tool.
- Average trade size is largest in Fear ($7,816) and smallest in Extreme Greed ($3,112); sell-side activity rises steadily into Greed, consistent with profit-taking rather than momentum-chasing.
- Trader behavior is heterogeneous: some accounts are clearly greed-aligned trend followers, others are fear-aligned contrarians.

Full write-up with charts and methodology: [`report/Primetrade_Sentiment_Analysis_Report.docx`](report/Primetrade_Sentiment_Analysis_Report.docx)

## Repository Structure

```
├── sentiment_trader_analysis.py   # Full analysis pipeline (merge, metrics, charts)
├── data/
│   └── fear_greed_index.csv       # Bitcoin Fear/Greed Index (daily, 2018–2025)
├── charts/                        # Generated PNG charts
├── report/                        # Full Word report
└── README.md
```

**Note on data:** `historical_data.csv` (the raw Hyperliquid trade data, ~46MB) is not included in this repo due to size. See [Data Source](#data-source) below to get it, then place it in `data/` before running the script.

## Setup & Usage

```bash
pip install pandas numpy matplotlib scipy

# Place historical_data.csv in the data/ folder, then:
python sentiment_trader_analysis.py
```

This will print summary tables (PnL, win rate, sizing, side mix, top traders, coin concentration) and save 4 charts to the working directory.

## Methodology

1. Trade timestamps were parsed and normalized to calendar dates, then joined to the daily sentiment index on that date (99.997% match rate).
2. "Closed" trades (non-zero Closed PnL) were isolated for PnL and win-rate analysis; the full trade set was used for volume and sizing metrics.
3. Aggregate and per-trader PnL, win rates, trade sizing, buy/sell mix, fee burden, and asset concentration were computed by sentiment regime.
4. Statistical significance of PnL differences between regimes was tested with Welch's t-test.

See the full report for detailed methodology, limitations, and strategy implications.

## Data Source

- **Bitcoin Fear/Greed Index**: daily sentiment classification (Extreme Fear → Extreme Greed)
- **Historical Trader Data**: Hyperliquid trade-level execution data (account, coin, price, size, side, closed PnL, fees, timestamps)

## Limitations

- Only 32 accounts, so trader-level conclusions are illustrative rather than statistically robust individually.
- "Closed PnL" is per-fill, not reconstructed into complete round-trip trades.
- The Fear/Greed Index is Bitcoin-specific; its relevance to altcoin-heavy trading (HYPE, SOL, etc.) is an approximation.
- Correlation and significance testing describe association, not causation.

---

**Author:** Aanya Jain — [GitHub](https://github.com/aanya1625) · [LinkedIn](https://linkedin.com/in/aanya-jain-31a4b9307)
