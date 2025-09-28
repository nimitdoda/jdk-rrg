import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def calculate_rrg_metrics(data, benchmark_symbol, lookback_ratio, lookback_momentum):
    """
    Calculates JdK RS-Ratio and JdK RS-Momentum.
    """
    # Calculate Relative Strength (RS)
    rs = data.div(data[benchmark_symbol], axis=0)

    # Calculate JdK RS-Ratio
    rs_ratio = (rs / rs.rolling(window=lookback_ratio).mean()) * 100

    # Calculate JdK RS-Momentum
    rs_momentum = (rs_ratio / rs_ratio.shift(lookback_momentum) - 1) * 100

    return rs_ratio, rs_momentum

def plot_rrg(rs_ratio, rs_momentum, benchmark_symbol, title, tail_length, filename):
    """
    Generates and saves the RRG plot.
    """
    fig, ax = plt.subplots(figsize=(12, 12))

    # Quadrant lines
    ax.axhline(0, color='black', linewidth=0.5)
    ax.axvline(100, color='black', linewidth=0.5)

    # Quadrant labels
    ax.text(100.5, 0.5, 'Leading', fontsize=12, color='green')
    ax.text(99.5, 0.5, 'Improving', fontsize=12, color='blue', ha='right')
    ax.text(99.5, -0.5, 'Lagging', fontsize=12, color='red', ha='right', va='top')
    ax.text(100.5, -0.5, 'Weakening', fontsize=12, color='orange', va='top')

    # Plot data points and tails
    for symbol in rs_ratio.columns:
        if symbol == benchmark_symbol:
            continue

        if len(rs_ratio[symbol].dropna()) < tail_length:
            continue

        x = rs_ratio[symbol].iloc[-tail_length:]
        y = rs_momentum[symbol].iloc[-tail_length:]

        if x.isnull().any() or y.isnull().any():
            continue

        ax.plot(x, y, marker='o', markersize=3, alpha=0.5)
        ax.scatter(x.iloc[-1], y.iloc[-1], alpha=0.9, s=50)
        ax.annotate(symbol, (x.iloc[-1], y.iloc[-1]), xytext=(5, 5), textcoords='offset points')

    ax.set_title(title)
    ax.set_xlabel('JdK RS-Ratio')
    ax.set_ylabel('JdK RS-Momentum')
    ax.grid(True)

    plt.savefig(filename)
    print(f"Saved chart to {filename}")
    plt.close()

def main():
    """
    Main function to generate RRG charts using proxy indices.
    """
    sectors = {
        "Auto": ['M&M.NS', 'MARUTI.NS', 'TATAMOTORS.NS', 'BAJAJ-AUTO.NS', 'EICHERMOT.NS', 'TVSMOTOR.NS', 'HEROMOTOCO.NS', 'MOTHERSON.NS'],
        "Bank": ['HDFCBANK.NS', 'ICICIBANK.NS', 'SBIN.NS', 'KOTAKBANK.NS', 'AXISBANK.NS', 'INDUSINDBK.NS', 'FEDERALBNK.NS', 'IDFCFIRSTB.NS'],
        "FinSrv": ['HDFCBANK.NS', 'ICICIBANK.NS', 'AXISBANK.NS', 'PFC.NS'],
        "FMCG": ['HINDUNILVR.NS', 'NESTLEIND.NS', 'VBL.NS', 'BRITANNIA.NS', 'GODREJCP.NS'],
        "IT": ['TCS.NS', 'INFY.NS', 'HCLTECH.NS', 'TECHM.NS', 'PERSISTENT.NS', 'OFSS.NS', 'COFORGE.NS', 'LTIM.NS', 'MPHASIS.NS'],
        "Media": ['SUNTV.NS', 'ZEEL.NS', 'PVRINOX.NS', 'TV18BRDCST.NS', 'NETWORK18.NS'],
        "Metal": ['TATASTEEL.NS', 'JSWSTEEL.NS', 'HINDALCO.NS', 'ADANIENT.NS', 'HINDZINC.NS', 'NMDC.NS', 'LLOYDSME.NS', 'JSL.NS', 'SAIL.NS'],
        "Pharma": ['SUNPHARMA.NS', 'DIVISLAB.NS', 'CIPLA.NS', 'TORNTPHARM.NS', 'DRREDDY.NS', 'MANKIND.NS', 'ZYDUSLIFE.NS', 'LUPIN.NS'],
        "PvtBank": ['HDFCBANK.NS', 'ICICIBANK.NS', 'KOTAKBANK.NS', 'AXISBANK.NS'],
        "PSUBank": ['SBIN.NS', 'BANKBARODA.NS', 'PNB.NS', 'CANBK.NS', 'UNIONBANK.NS', 'INDIANB.NS'],
        "Realty": ['DLF.NS', 'LODHA.NS', 'GODREJPROP.NS', 'PHOENIXLTD.NS', 'OBEROIRLTY.NS', 'PRESTIGE.NS', 'BRIGADE.NS', 'SOBHA.NS']
    }

    benchmark_ticker = "^NSEI"
    all_stock_tickers = list(set([ticker for sublist in sectors.values() for ticker in sublist]))
    all_tickers_to_fetch = all_stock_tickers + [benchmark_ticker]

    # --- Swing & Position Trading (Weekly) ---
    print("Fetching weekly data...")
    raw_weekly_data = yf.download(all_tickers_to_fetch, period="2y", interval="1wk", group_by='ticker')

    weekly_close_prices = pd.DataFrame()
    for ticker in all_tickers_to_fetch:
        if ticker in raw_weekly_data and not raw_weekly_data[ticker].empty:
            weekly_close_prices[ticker] = raw_weekly_data[ticker]['Close']

    weekly_close_prices.dropna(axis=1, how='all', inplace=True)

    if benchmark_ticker not in weekly_close_prices.columns:
        print(f"Failed to download benchmark ticker {benchmark_ticker} for weekly data. Exiting.")
        return

    proxy_indices_weekly = pd.DataFrame()
    for sector, tickers in sectors.items():
        valid_tickers = [t for t in tickers if t in weekly_close_prices.columns]
        if valid_tickers:
            proxy_indices_weekly[sector] = weekly_close_prices[valid_tickers].mean(axis=1)

    proxy_indices_weekly[benchmark_ticker] = weekly_close_prices[benchmark_ticker]
    proxy_indices_weekly.dropna(inplace=True)

    rs_ratio_swing, rs_momentum_swing = calculate_rrg_metrics(proxy_indices_weekly, benchmark_ticker, 10, 12)
    plot_rrg(rs_ratio_swing, rs_momentum_swing, benchmark_ticker, "Swing & Position Trading RRG (Weekly)", 12, "swing_trading_rrg.png")
    print("Generated Swing Trading RRG.")

    # --- Monthly RRG for Portfolio Rotation ---
    print("Fetching monthly data...")
    raw_monthly_data = yf.download(all_tickers_to_fetch, period="5y", interval="1mo", group_by='ticker')

    monthly_close_prices = pd.DataFrame()
    for ticker in all_tickers_to_fetch:
        if ticker in raw_monthly_data and not raw_monthly_data[ticker].empty:
            monthly_close_prices[ticker] = raw_monthly_data[ticker]['Close']

    monthly_close_prices.dropna(axis=1, how='all', inplace=True)

    if benchmark_ticker not in monthly_close_prices.columns:
        print(f"Failed to download benchmark ticker {benchmark_ticker} for monthly data. Exiting.")
        return

    proxy_indices_monthly = pd.DataFrame()
    for sector, tickers in sectors.items():
        valid_tickers = [t for t in tickers if t in monthly_close_prices.columns]
        if valid_tickers:
            proxy_indices_monthly[sector] = monthly_close_prices[valid_tickers].mean(axis=1)

    proxy_indices_monthly[benchmark_ticker] = monthly_close_prices[benchmark_ticker]
    proxy_indices_monthly.dropna(inplace=True)

    rs_ratio_monthly, rs_momentum_monthly = calculate_rrg_metrics(proxy_indices_monthly, benchmark_ticker, 12, 12)
    plot_rrg(rs_ratio_monthly, rs_momentum_monthly, benchmark_ticker, "Monthly RRG for Portfolio Rotation", 9, "monthly_rrg.png")
    print("Generated Monthly RRG.")

if __name__ == "__main__":
    main()