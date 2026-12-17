"""沪深300 PE分位策略回测
安装: pip install akshare pandas matplotlib
运行: python hs300_pe_backtest.py            (在线取数)
      python hs300_pe_backtest.py data.csv   (本地CSV, 列: date,close,pe[,tr])
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BUY, SELL = 0.30, 0.70
YEARS = 10
FEE = 0.001        # 单边费用
CASH_RATE = 0.02   # 空仓年化收益(假设值)


def load():
    if len(sys.argv) > 1:
        df = pd.read_csv(sys.argv[1], parse_dates=["date"]).set_index("date").sort_index()
        if "tr" not in df:
            df["tr"] = df["close"]
        return df
    import akshare as ak
    raw = ak.stock_index_pe_lg(symbol="沪深300")
    raw["日期"] = pd.to_datetime(raw["日期"])
    df = raw.set_index("日期")[["指数", "滚动市盈率"]]
    df.columns = ["close", "pe"]
    df = df.sort_index()
    try:  # 全收益指数(含分红)
        t = ak.stock_zh_index_hist_csindex(
            symbol="H00300", start_date="20050101",
            end_date=pd.Timestamp.today().strftime("%Y%m%d"))
        t["日期"] = pd.to_datetime(t["日期"])
        df["tr"] = t.set_index("日期")["收盘"].astype(float)
        df["tr"] = df["tr"].ffill()
    except Exception as e:
        print("全收益指数获取失败, 改用价格指数(不含分红):", e)
        df["tr"] = df["close"]
    return df


def backtest(df):
    df = df.dropna(subset=["close", "pe", "tr"]).copy()
    # 只用当日及之前10年的数据, 避免偷看未来
    df["pct"] = df["pe"].rolling(f"{YEARS * 365}D").rank(pct=True)
    start = df.index[0] + pd.DateOffset(years=YEARS)
    df = df[df.index >= start].copy()
    if len(df) < 2:
        sys.exit(f"数据不足: 需要超过{YEARS}年")

    signal = pd.Series(np.nan, index=df.index)
    signal[df["pct"] < BUY] = 1
    signal[df["pct"] > SELL] = 0
    holding = signal.ffill().fillna(0)
    # 收盘出信号, 下一交易日收盘成交, 再下一日开始计收益
    pos = holding.shift(2).fillna(0)

    ret = df["tr"].pct_change().fillna(0)
    days = df.index.to_series().diff().dt.days.fillna(0)
    cash = (1 + CASH_RATE) ** (days / 365) - 1
    cost = pos.diff().abs().fillna(0) * FEE
    df["pos"] = pos
    df["strategy"] = (1 + pos * ret + (1 - pos) * cash - cost).cumprod()
    df["hold"] = (1 + ret).cumprod()
    return df


def report(df):
    years = (df.index[-1] - df.index[0]).days / 365
    print(f"回测区间: {df.index[0]:%Y-%m-%d} ~ {df.index[-1]:%Y-%m-%d}")
    for col, name in [("strategy", "PE分位策略"), ("hold", "一直持有")]:
        nav = df[col]
        dd = (nav / nav.cummax() - 1).min()
        print(f"{name}: 总收益 {nav.iloc[-1] - 1:.1%}, "
              f"年化 {nav.iloc[-1] ** (1 / years) - 1:.1%}, 最大回撤 {dd:.1%}")
    print(f"持仓时间占比: {df['pos'].mean():.0%}")
    change = df["pos"].diff().fillna(0)
    for d in df.index[change != 0]:
        print(f"  {d:%Y-%m-%d} {'买入' if change[d] > 0 else '卖出'} "
              f"指数 {df.at[d, 'close']:.0f}")
    print(f"最新: PE {df['pe'].iloc[-1]:.2f}, 10年分位 {df['pct'].iloc[-1]:.0%}")


def plot(df):
    plt.rcParams["font.sans-serif"] = [
        "SimHei", "PingFang SC", "Arial Unicode MS", "Noto Sans CJK SC"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(13, 11), sharex=True)

    a1.plot(df["close"], color="black", label="沪深300")
    change = df["pos"].diff().fillna(0)
    for mask, m, c, n in [(change > 0, "^", "red", "买入"),
                          (change < 0, "v", "green", "卖出")]:
        a1.scatter(df.index[mask], df["close"][mask], marker=m,
                   color=c, s=90, label=n, zorder=3)
    b = a1.twinx()
    b.plot(df["pe"], color="tab:blue", alpha=0.6)
    b.set_ylabel("PE-TTM", color="tab:blue")
    a1.set_title("指数点位与PE")
    a1.legend(loc="upper left")

    a2.plot(df["pct"] * 100, color="tab:purple")
    a2.axhline(BUY * 100, color="red", ls="--")
    a2.axhline(SELL * 100, color="green", ls="--")
    a2.set_title("PE 10年分位(%)")

    a3.plot(df["strategy"], label="PE分位策略")
    a3.plot(df["hold"], label="一直持有")
    a3.set_title("净值对比")
    a3.legend()

    plt.tight_layout()
    plt.savefig("hs300_pe_backtest.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    data = backtest(load())
    report(data)
    plot(data)
