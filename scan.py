# -*- coding: utf-8 -*-
"""
Lquant · A股全市场选股扫描器(腾讯前复权K线 + 并发)
数据源: 腾讯 newfqkline(前复权,含成交额) / 股票列表用 baostock(仅一次,缓存)
"""
import os
import time
import json
import pickle
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
os.makedirs(DATA, exist_ok=True)

COUNT = 800                       # 每只取最近800根日K(约3.2年,保证250日成本线回放有效)
CACHE_PKL = os.path.join(DATA, "market_cache.pkl")
SIGNALS_JSON = os.path.join(DATA, "signals.json")
LIST_JSON = os.path.join(DATA, "stock_list.json")

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                    "Chrome/124.0 Safari/537.36",
      "Referer": "https://gu.qq.com/"}
_rate_lock = threading.Lock()
_last_req = [0.0]
MIN_INTERVAL = 0.05               # 全局最小请求间隔 50ms
_thread_interval = 0.12           # 每线程额外间隔


def rate_limit():
    with _rate_lock:
        dt = time.time() - _last_req[0]
        if dt < MIN_INTERVAL:
            time.sleep(MIN_INTERVAL - dt)
        _last_req[0] = time.time()


def get_stock_list():
    """A股代码+名称列表(带市场前缀),优先读缓存"""
    if os.path.exists(LIST_JSON):
        with open(LIST_JSON, encoding="utf-8") as f:
            lst = json.load(f)
        if lst:
            return lst
    import baostock as bs
    bs.login()
    rs = bs.query_all_stock(day="2026-08-14")
    out = []
    while rs.error_code == "0" and rs.next():
        code, status, name = rs.get_row_data()
        if status == "1" and code.startswith(("sh.60", "sh.688", "sz.00", "sz.30")):
            out.append((code, name))
    bs.logout()
    with open(LIST_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    return out


def fetch(code):
    """返回 (code, name, df) 或 None"""
    pre, sym = code.split(".")
    url = (f"https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"
           f"?param={pre}{sym},day,,,{COUNT},qfq")
    for attempt in range(3):
        rate_limit()
        try:
            req = urllib.request.Request(url, headers=UA)
            j = json.loads(urllib.request.urlopen(req, timeout=15).read().decode("utf-8"))
            d = j.get("data", {}).get(f"{pre}{sym}")
            if not d:
                time.sleep(0.8); continue
            k = d.get("qfqday") or d.get("day") or []
            if len(k) < 60:
                return None
            rows = []
            for r in k:
                # [date, open, close, high, low, volume, {}, 换手率%, amount(万元), '']
                rows.append((r[0], float(r[1]), float(r[3]), float(r[4]), float(r[2]),
                             float(r[5]), float(r[8])))
            df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close",
                                             "volume_raw", "amount_wan"])
            # --- 成交量单位自适应: 腾讯 newfqkline 的 volume 字段 有的股票是「手」有的直接是「股」 ---
            # 用「成交额(万元)/成交量」应≈股价 来判断单位(两候选相差100倍,不会误判)
            c = df["close"].iloc[-1]; v = df["volume_raw"].iloc[-1]; a = df["amount_wan"].iloc[-1]
            factor = 100                      # 默认: 手 → ×100 = 股
            if v > 0 and a > 0:
                if abs(a * 1e4 / v - c) < abs(a * 1e4 / (v * 100) - c):
                    factor = 1                # 本来就是股
            df["volume"] = df["volume_raw"] * factor
            df["amount"] = df["amount_wan"] * 1e4
            df = df.drop(columns=["volume_raw", "amount_wan"])
            return df
        except Exception:
            time.sleep(0.6)
    return None


def add_indicators(df):
    d = df.sort_values("date").reset_index(drop=True)
    d["volratio"] = d["volume"] / d["volume"].shift(1)
    gs = (d["volratio"] >= 2) & (d["volratio"] < 3)
    # 放量支撑线(向量化): 每个2~3倍放量日的最低价,向后延续到下一个放量信号
    sup = pd.Series(np.nan, index=d.index)
    sup[gs] = d["low"]
    d["sup_vol"] = sup.ffill().values
    d["sig_vol23"] = gs
    d["sig_vol5"] = d["volratio"] >= 5
    # 加权成本线: 前复权坐标系下的量价加权(Σ典型价×量/Σ量),与复权价格一致,分红/拆股自动对齐
    tp = (d["high"] + d["low"] + d["close"]) / 3
    wv = tp * d["volume"]
    d["vwap60"] = wv.rolling(60).sum() / d["volume"].rolling(60).sum()
    d["vwap250"] = wv.rolling(250).sum() / d["volume"].rolling(250).sum()
    ema12 = d["close"].ewm(span=12, adjust=False).mean()
    ema26 = d["close"].ewm(span=26, adjust=False).mean()
    d["flow_s"] = ema12 / ema26 - 1
    d["flow_a"] = d["flow_s"].diff()
    sign = np.sign(d["close"].diff()).fillna(0)
    d["senti"] = sign.rolling(20).mean()
    # --- 阿隆震荡 Aroon (情绪面) ---
    N = 25
    h = d["high"].to_numpy(float)
    l = d["low"].to_numpy(float)
    wh = np.lib.stride_tricks.sliding_window_view(h, N)
    wl = np.lib.stride_tricks.sliding_window_view(l, N)
    # 反转窗口后 argmax/argmin 直接就是"距今最近N日最高/最低点的天数"(今天=0)
    dsh = np.argmax(wh[:, ::-1], axis=1)
    dsl = np.argmin(wl[:, ::-1], axis=1)
    aroon_up = np.full(len(d), np.nan)
    aroon_dn = np.full(len(d), np.nan)
    aroon_up[N - 1:] = 100 * (N - dsh) / N
    aroon_dn[N - 1:] = 100 * (N - dsl) / N
    d["aroon_up"] = aroon_up
    d["aroon_dn"] = aroon_dn
    d["aroon"] = aroon_up - aroon_dn
    ll = d["low"].rolling(14).min()
    hh = d["high"].rolling(14).max()
    pos = (d["close"] - ll) / (hh - ll).replace(0, np.nan)
    d["band"] = pos.rolling(5).mean() - pos.rolling(10).mean()
    d["low120"] = d["low"].rolling(120).min()
    d["sig_low120"] = d["low"] == d["low120"]
    d["rising60"] = d["sup_vol"] >= d["sup_vol"].shift(60)
    d["pct"] = d["close"].pct_change() * 100
    # 均线
    d["ma20"] = d["close"].rolling(20).mean()
    d["ma60"] = d["close"].rolling(60).mean()
    d["ma120"] = d["close"].rolling(120).mean()
    d["ma250"] = d["close"].rolling(250).mean()
    # --- 筹码集中·收敛: 半年大跌+长期横盘+均线贴平+筹码集中+围绕均线晃荡 ---
    c = d["close"]; h = d["high"]; l = d["low"]
    year_high = c.rolling(240, min_periods=200).max()
    high120 = c.rolling(120).max()
    A = (high120 < year_high) & (c < year_high * 0.75)                  # 一年高点≥120日前且回撤≥25%
    r60 = (h.rolling(60).max() - l.rolling(60).min()) / c
    r10 = (h.rolling(10).max() - l.rolling(10).min()) / c
    B = (r60 <= 0.28) & (r10 <= 0.12)                                   # 60日振幅≤28%,近2周≤12%(上下不破)
    spread = (np.maximum.reduce([d["ma20"], d["ma60"], d["ma120"]])
              - np.minimum.reduce([d["ma20"], d["ma60"], d["ma120"]])) / c
    flat20 = (d["ma20"] / d["ma20"].shift(20) - 1).abs() <= 0.06        # 均线粘合且走平
    C = (spread <= 0.07) & flat20
    D = ((c / d["vwap60"] - 1).abs() <= 0.10) & ((c / d["vwap250"] - 1).abs() <= 0.15)  # 上下筹码清空
    above = c > d["ma20"]
    crosses = above.astype(int).diff().abs()
    E = crosses.rolling(20).sum() >= 4                                  # 近20日围绕MA20上下穿越≥4次
    d["consol"] = (A & B & C & D & E).fillna(False)
    return d


def _signal_from_row(row, code, name):
    """从一行(含指标列)提取信号字典"""
    close = row["close"]; sup = row["sup_vol"]
    sup_ok = bool(np.isfinite(sup)) if sup is not None else False
    hold = bool(close > sup) if sup_ok else False
    vwap60 = row["vwap60"]; vwap250 = row["vwap250"]
    cost_bull = bool(close > vwap60 > vwap250) if (np.isfinite(vwap60) and np.isfinite(vwap250)) else False
    flow_long = bool(row["flow_s"] > 0)
    flow_accel = bool(row["flow_a"] > 0)
    rising = bool(row["rising60"]) if sup_ok else False
    senti_low = bool(row["senti"] < -0.5)
    low120 = bool(row["sig_low120"])
    aroon_long = bool(row["aroon"] > 0) if np.isfinite(row["aroon"]) else False

    hits = []
    if sup_ok and (row["sig_vol23"] or row["sig_vol5"]):
        hits.append("今日放量")
    if hold:
        hits.append("放量支撑")
    if flow_long and flow_accel:
        hits.append("资金堆量")
    if cost_bull:
        hits.append("成本线走牛")
    if rising:
        hits.append("支撑上移")
    if senti_low:
        hits.append("情绪洼地")
    if low120:
        hits.append("120日低吸")
    if (senti_low or low120) and hold:
        hits.append("超跌·站支撑")     # 超跌但站在放量支撑线上方(质量档)
    if bool(row["consol"]):
        hits.append("筹码集中·收敛")   # 横盘收敛形态
    # 四维共振 = 形态(站支撑+支撑上移) + 资金(红柱+蓝柱) + 筹码(成本线走牛) + 情绪(阿隆震荡为正)
    four = hold and flow_long and flow_accel and cost_bull and rising and aroon_long
    if four:
        hits.append("四维共振")

    return {
        "code": code, "name": name,
        "close": round(float(close), 3),
        "pct": round(float(row["pct"]), 2) if np.isfinite(row["pct"]) else None,
        "volratio": round(float(row["volratio"]), 2) if np.isfinite(row["volratio"]) else None,
        "sup": round(float(sup), 3) if sup_ok else None,
        "dist_sup": round(float(close / sup - 1) * 100, 2) if sup_ok else None,
        "vwap60": round(float(vwap60), 3) if np.isfinite(vwap60) else None,
        "vwap250": round(float(vwap250), 3) if np.isfinite(vwap250) else None,
        "flow_s": round(float(row["flow_s"]), 4) if np.isfinite(row["flow_s"]) else None,
        "flow_a": round(float(row["flow_a"]), 4) if np.isfinite(row["flow_a"]) else None,
        "senti": round(float(row["senti"]), 3) if np.isfinite(row["senti"]) else None,
        "band": round(float(row["band"]), 4) if np.isfinite(row["band"]) else None,
        "low120": low120, "four_resonance": four, "score": len(set(hits)), "hits": hits,
    }


def signals_for(d, code, name):
    """最新一行的信号"""
    return _signal_from_row(d.iloc[-1], code, name)


def signals_at(d, code, name, date):
    """指定历史日期那一行的信号(直接用已算好的指标列,无重算/无未来函数)"""
    sub = d[d["date"] == date]
    if len(sub) == 0:
        return None
    return _signal_from_row(sub.iloc[-1], code, name)


def forward_from(d, date, horizons=(5, 10, 20, 60)):
    """指定日期之后未来N日的收益(相对当日收盘),超出数据末尾为 None"""
    dates = d["date"].values
    c = d["close"].values
    idx = int(np.searchsorted(dates, date, side="right")) - 1
    if idx < 0 or dates[idx] != date:
        return {}
    out = {}
    for h in horizons:
        j = idx + h
        out[f"fwd{h}"] = round(float(c[j] / c[idx] - 1), 4) if j < len(c) else None
    return out


def main():
    stocks = get_stock_list()
    print(f"A股候选: {len(stocks)} 只", flush=True)
    cache = {}
    done = 0
    t0 = time.time()

    def work(item):
        code, name = item
        df = fetch(code)
        if df is None:
            return None
        try:
            return code, name, add_indicators(df)
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(work, s): s for s in stocks}
        for fu in as_completed(futs):
            r = fu.result()
            if r:
                cache[r[0]] = (r[1], r[2])
            done += 1
            if done % 500 == 0:
                el = time.time() - t0
                print(f"进度 {done}/{len(stocks)}  用时{el:.0f}s  有效{len(cache)}只", flush=True)
                with open(CACHE_PKL, "wb") as f:
                    pickle.dump(cache, f)

    with open(CACHE_PKL, "wb") as f:
        pickle.dump(cache, f)

    signals = []
    for code, (name, d) in cache.items():
        try:
            signals.append(signals_for(d, code, name))
        except Exception:
            pass
    signals.sort(key=lambda x: (-x["score"], -(x["volratio"] or 0), -(x["pct"] or 0)))

    with open(SIGNALS_JSON, "w") as f:
        json.dump({"scan_time": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "total": len(signals), "signals": signals}, f, ensure_ascii=False)

    four = [s for s in signals if s["four_resonance"]]
    print(f"\n完成: 共 {len(signals)} 只 | 四维共振 {len(four)} 只 | 今日放量 {sum(1 for s in signals if '今日放量' in s['hits'])} 只", flush=True)
    print("TOP 四维共振:", flush=True)
    for s in four[:20]:
        print(f"  {s['code']} {s['name']} 收{s['close']} 涨{s['pct']}% 量比{s['volratio']} 距支撑{s['dist_sup']}%", flush=True)


if __name__ == "__main__":
    main()
