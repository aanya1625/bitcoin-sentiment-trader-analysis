"""
Trader Performance vs. Bitcoin Market Sentiment
------------------------------------------------
Primetrade.ai Data Science Internship Assignment

Merges Hyperliquid historical trade data with the Bitcoin Fear/Greed Index
(joined on calendar date) and analyzes how sentiment regime relates to
trader profitability, win rate, position sizing, and directional bias.

Inputs (place in the same folder or update paths below):
    - historical_data.csv   : Hyperliquid trade-level data
    - fear_greed_index.csv  : Daily Fear/Greed sentiment index

Outputs:
    - Printed summary tables (PnL, win rate, sizing, side mix, fees,
      top traders, coin concentration)
    - PNG charts (chart1..chart5) saved to the working directory

Run: python sentiment_trader_analysis.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

pd.set_option('display.width', 140)
pd.set_option('display.max_columns', 20)
pd.set_option('display.float_format', lambda x: f'{x:,.2f}')

FEAR_GREED_PATH = 'fear_greed_index.csv'
HISTORICAL_PATH = 'historical_data.csv'

SENT_ORDER = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
COLORS = ['#8B0000', '#E06666', '#B5B5B5', '#6AA84F', '#274E13']


# =========================================================================
# 1. LOAD & CLEAN
# =========================================================================
def load_and_merge(fg_path=FEAR_GREED_PATH, hd_path=HISTORICAL_PATH):
    fg = pd.read_csv(fg_path)
    fg['date'] = pd.to_datetime(fg['date'])
    fg = fg[['date', 'classification', 'value']].rename(columns={'value': 'sentiment_score'})

    hd = pd.read_csv(hd_path)
    hd['datetime'] = pd.to_datetime(hd['Timestamp IST'], format='%d-%m-%Y %H:%M')
    hd['date'] = hd['datetime'].dt.normalize()
    hd = hd.rename(columns={
        'Account': 'account', 'Coin': 'coin', 'Execution Price': 'exec_price',
        'Size Tokens': 'size_tokens', 'Size USD': 'size_usd', 'Side': 'side',
        'Start Position': 'start_position', 'Direction': 'direction',
        'Closed PnL': 'closed_pnl', 'Fee': 'fee'
    })

    merged = hd.merge(fg, on='date', how='left')
    merged['classification'] = pd.Categorical(merged['classification'], categories=SENT_ORDER, ordered=True)

    match_rate = 1 - merged['classification'].isna().mean()
    print(f"Merged {len(merged):,} trades. Sentiment match rate: {match_rate*100:.3f}%")
    return merged, fg


# =========================================================================
# 2. CORE METRICS
# =========================================================================
def core_metrics(merged):
    closed = merged[merged['closed_pnl'] != 0].copy()
    closed['is_win'] = closed['closed_pnl'] > 0

    pnl_by_sent = closed.groupby('classification', observed=True)['closed_pnl'].agg(
        total_pnl='sum', avg_pnl='mean', median_pnl='median', trade_count='count'
    )
    win_rate = closed.groupby('classification', observed=True)['is_win'].mean() * 100
    size_by_sent = merged.groupby('classification', observed=True)['size_usd'].agg(
        avg_size_usd='mean', total_volume_usd='sum'
    )
    side_mix = pd.crosstab(merged['classification'], merged['side'], normalize='index') * 100

    print("\n=== PnL by Sentiment ===\n", pnl_by_sent)
    print("\n=== Win Rate (%) by Sentiment ===\n", win_rate.round(2))
    print("\n=== Avg Trade Size & Volume by Sentiment ===\n", size_by_sent)
    print("\n=== Buy/Sell Mix (%) by Sentiment ===\n", side_mix.round(1))

    # Significance test: Extreme Greed vs Extreme Fear
    ef = closed[closed['classification'] == 'Extreme Fear']['closed_pnl']
    eg = closed[closed['classification'] == 'Extreme Greed']['closed_pnl']
    t, p = stats.ttest_ind(eg, ef, equal_var=False)
    print(f"\nWelch's t-test (Extreme Greed vs Extreme Fear avg PnL): t={t:.3f}, p={p:.4f}")

    return closed


def top_trader_breakdown(closed, n=5):
    top = closed.groupby('account')['closed_pnl'].sum().sort_values(ascending=False).head(10)
    print("\n=== Top 10 Accounts by Total Closed PnL ===\n", top)
    pivot = closed[closed['account'].isin(top.head(n).index)].pivot_table(
        index='account', columns='classification', values='closed_pnl', aggfunc='sum', observed=True
    )
    print(f"\n=== Top {n} Traders: PnL by Sentiment Regime ===\n", pivot.round(0))
    return top


def coin_concentration(merged):
    for regime in ['Extreme Fear', 'Extreme Greed']:
        sub = merged[merged['classification'] == regime]
        top_coins = sub.groupby('coin')['size_usd'].sum().sort_values(ascending=False).head(5)
        print(f"\n=== Top Coins by Volume — {regime} ===\n", top_coins.round(0))


# =========================================================================
# 3. VISUALIZATIONS
# =========================================================================
def make_charts(merged, closed, fg):
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False

    # Chart 1: Total & avg PnL
    pnl = closed.groupby('classification', observed=True)['closed_pnl'].agg(['sum', 'mean']).reindex(SENT_ORDER)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].bar(SENT_ORDER, pnl['sum'] / 1e6, color=COLORS)
    axes[0].set_title('Total Closed PnL by Sentiment'); axes[0].set_ylabel('Total PnL ($M)')
    axes[0].tick_params(axis='x', rotation=20)
    axes[1].bar(SENT_ORDER, pnl['mean'], color=COLORS)
    axes[1].set_title('Avg PnL per Trade by Sentiment'); axes[1].set_ylabel('Avg PnL ($)')
    axes[1].tick_params(axis='x', rotation=20)
    plt.tight_layout(); plt.savefig('chart1_pnl_by_sentiment.png', dpi=150); plt.close()

    # Chart 2: Win rate
    closed['is_win'] = closed['closed_pnl'] > 0
    wr = (closed.groupby('classification', observed=True)['is_win'].mean() * 100).reindex(SENT_ORDER)
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(SENT_ORDER, wr, color=COLORS)
    ax.set_title('Win Rate by Sentiment'); ax.set_ylabel('Win Rate (%)'); ax.set_ylim(0, 100)
    ax.tick_params(axis='x', rotation=20)
    for b, v in zip(bars, wr):
        ax.text(b.get_x() + b.get_width()/2, v + 1.5, f'{v:.1f}%', ha='center', fontweight='bold')
    plt.tight_layout(); plt.savefig('chart2_winrate_by_sentiment.png', dpi=150); plt.close()

    # Chart 3: Size & side mix
    size = merged.groupby('classification', observed=True)['size_usd'].mean().reindex(SENT_ORDER)
    side = pd.crosstab(merged['classification'], merged['side'], normalize='index').reindex(SENT_ORDER) * 100
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].bar(SENT_ORDER, size, color=COLORS)
    axes[0].set_title('Avg Trade Size by Sentiment'); axes[0].set_ylabel('Avg Size ($)')
    axes[0].tick_params(axis='x', rotation=20)
    side.plot(kind='bar', stacked=True, ax=axes[1], color=['#4A86C8', '#E69138'])
    axes[1].set_title('Buy vs Sell Mix by Sentiment'); axes[1].tick_params(axis='x', rotation=20)
    plt.tight_layout(); plt.savefig('chart3_size_and_side.png', dpi=150); plt.close()

    # Chart 4: Time series overlay
    daily = closed.groupby('date').agg(daily_pnl=('closed_pnl', 'sum')).reset_index().merge(fg, on='date', how='left')
    fig, ax1 = plt.subplots(figsize=(14, 5.5))
    ax1.bar(daily['date'], daily['daily_pnl']/1000, color='#4A86C8', alpha=0.6, width=1)
    ax1.set_ylabel('Daily Closed PnL ($K)'); ax1.axhline(0, color='gray', linewidth=0.8)
    ax2 = ax1.twinx()
    ax2.plot(daily['date'], daily['sentiment_score'], color='#B45F06', linewidth=1.3, alpha=0.85)
    ax2.set_ylabel('Fear/Greed Score')
    ax1.set_title('Daily Trader PnL vs Sentiment Score')
    plt.tight_layout(); plt.savefig('chart4_timeseries_overlay.png', dpi=150); plt.close()

    corr = daily['daily_pnl'].corr(daily['sentiment_score'])
    print(f"\nCorrelation (daily PnL vs sentiment score): {corr:.4f}")

    print("\nCharts saved: chart1..chart4 PNG files.")


# =========================================================================
# MAIN
# =========================================================================
if __name__ == '__main__':
    merged, fg = load_and_merge()
    closed = core_metrics(merged)
    top_trader_breakdown(closed)
    coin_concentration(merged)
    make_charts(merged, closed, fg)
