# -*- coding: utf-8 -*-
"""
策略有效性分析(事件研究): 统计每个信号历史上触发后未来 N 日的表现。
结果按信号类型缓存到 data/effectiveness/*.json,数据重扫(scan_time 变化)后自动失效重算。
"""
import os
import time
import json
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
EFF_DIR = os.path.join(DATA, "effectiveness")
os.makedirs(EFF_DIR, exist_ok=True)

HORIZONS = [5, 10, 20, 60]
SIGNALS = ["今日放量", "放量突破", "资金堆量", "突破成本线", "情绪洼地", "120日低吸",
           "四维共振", "筹码集中·收敛", "超跌·站支撑"]


def signal_mask(d, sig):
    """返回该信号的事件布尔序列(点状触发,不是持续状态)"""
    if sig == "今日放量":
        return d["sig_vol23"] | d["sig_vol5"]
    if sig == "放量突破":                       # 收盘价首次站上放量支撑线
        above = d["close"] > d["sup_vol"]
        return above & ~above.shift(1).fillna(False)
    if sig == "资金堆量":                       # 红柱(做多)+蓝柱(加速)首次出现
        s = (d["flow_s"] > 0) & (d["flow_a"] > 0)
        return s & ~s.shift(1).fillna(False)
    if sig == "突破成本线":                     # 首次站上动态加权成本且动态>固定(走牛)
        above = d["close"] > d["vwap60"]
        return above & ~above.shift(1).fillna(False) & (d["vwap60"] > d["vwap250"])
    if sig == "情绪洼地":                       # 首次进入情绪洼地
        s = d["senti"] < -0.5
        return s & ~s.shift(1).fillna(False)
    if sig == "120日低吸":
        return d["sig_low120"]
    if sig == "四维共振":                       # 首次满足全部共振条件(含情绪面: 阿隆震荡为正)
        s = ((d["close"] > d["sup_vol"]) & (d["flow_s"] > 0) & (d["flow_a"] > 0)
             & (d["close"] > d["vwap60"]) & (d["vwap60"] > d["vwap250"]) & d["rising60"]
             & (d["aroon"] > 0))
        return s & ~s.shift(1).fillna(False)
    if sig == "筹码集中·收敛":                 # 横盘收敛形态首次形成
        s = d["consol"].fillna(False).astype(bool)
        return s & ~s.shift(1).fillna(False)
    if sig == "超跌·站支撑":                   # 超跌触发且站在放量支撑线上方
        senti = d["senti"]
        cross = (senti < -0.5) & (senti.shift(1).fillna(0) >= -0.5)
        sup_ok = d["sup_vol"].notna() & (d["close"] > d["sup_vol"])
        return (cross | d["sig_low120"]) & sup_ok
    return pd.Series(False, index=d.index)


def benchmark(cache):
    """全市场等权: 所有股票所有交易日的平均未来N日收益(基准)"""
    sums = {h: 0.0 for h in HORIZONS}
    n = {h: 0 for h in HORIZONS}
    for name, d in cache.values():
        c = d["close"].values
        L = len(c)
        for h in HORIZONS:
            if L > h:
                fwd = c[h:] / c[:-h] - 1
                sums[h] += float(fwd.sum())
                n[h] += len(fwd)
    return {str(h): (sums[h] / n[h] if n[h] else None) for h in HORIZONS}


def event_study(cache, sig):
    agg = {str(h): {"n": 0, "sum": 0.0, "sumsq": 0.0, "wins": 0} for h in HORIZONS}
    hist_edges = np.linspace(-0.30, 0.30, 31)          # 30 个区间, ±30%
    hist = np.zeros(len(hist_edges) - 1, dtype=int)
    for code, (name, d) in cache.items():
        m = signal_mask(d, sig).values
        if not m.any():
            continue
        c = d["close"].values
        L = len(c)
        pos = np.arange(L)
        for h in HORIZONS:
            idx = pos[m & (pos < L - h)]
            if len(idx) == 0:
                continue
            fwd = c[idx + h] / c[idx] - 1
            a = agg[str(h)]
            a["n"] += len(idx)
            a["sum"] += float(fwd.sum())
            a["sumsq"] += float((fwd * fwd).sum())
            a["wins"] += int((fwd > 0).sum())
        idx = pos[m & (pos < L - 20)]
        if len(idx):
            hist += np.histogram(c[idx + 20] / c[idx] - 1, bins=hist_edges)[0]

    out = {"signal": sig, "computed_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    for h in HORIZONS:
        a = agg[str(h)]
        n = a["n"]
        mean = a["sum"] / n if n else None
        var = a["sumsq"] / n - mean * mean if n else None
        out[f"h{h}"] = {"n": n,
                        "win": (a["wins"] / n) if n else None,
                        "mean": mean,
                        "std": (var ** 0.5) if (var is not None and var > 0) else None}
    out["hist"] = {"edges": [round(float(e), 4) for e in hist_edges], "counts": hist.tolist()}
    return out


def get_effectiveness(cache, sig, scan_time, force=False):
    """带本地缓存: 命中同 scan_time 的缓存直接复用;force=True 强制重算"""
    fp = os.path.join(EFF_DIR, f"{sig}.json")
    if not force and os.path.exists(fp):
        try:
            with open(fp, encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("scan_time") == scan_time:
                return cached, True
        except Exception:
            pass
    result = event_study(cache, sig)
    result["scan_time"] = scan_time
    try:
        with open(fp, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False)
    except Exception:
        pass
    return result, False


def _exit_sim(d, m, H, exit_rule, margin=0.05):
    """单只股票的离场模拟(向量化): 入场日在 t, 触发离场条件则 t+k 退出, 否则 t+H 到期。
    exit_rule: "stop"=跌破放量支撑线; "supdrop"=支撑价下移≥margin(支撑价反复下移不参与)"""
    close = d["close"].to_numpy(float)
    sup = d["sup_vol"].to_numpy(float)
    L = len(close)
    if exit_rule == "stop":
        trig = np.isfinite(sup) & (close < sup)
    elif exit_rule == "supdrop":
        trig = np.zeros(L, bool)
        trig[1:] = sup[1:] < sup[:-1] * (1 - margin)
    else:
        trig = np.zeros(L, bool)
    entries = np.where(m & (np.arange(L) < L - H))[0]
    if len(entries) == 0:
        return None
    idx = entries[:, None] + 1 + np.arange(H)
    E = trig[idx]                              # (n_entries, H): E[t,j] = 第 t+1+j 天是否触发
    has = E.any(axis=1)
    first = np.argmax(E, axis=1)
    exit_day = np.where(has, entries + 1 + first, entries + H)
    exit_day = np.minimum(exit_day, L - 1)
    ret = close[exit_day] / close[entries] - 1
    ns = close[entries + H] / close[entries] - 1   # 无离场持有 H 日
    return ret, has.astype(bool), (exit_day - entries).astype(float), ns


def event_study_exit(cache, sig, exit_rule, max_hold=60, margin=0.05):
    """带离场规则的事件研究,并与无离场持有 max_hold 日对比"""
    n = 0
    sum_ret = 0.0
    wins = 0
    exit_n = 0
    sum_hold = 0.0
    no_stop_sum = 0.0
    no_stop_wins = 0
    rets = []
    exit_rets = []
    surv_rets = []
    for code, (name, d) in cache.items():
        m = signal_mask(d, sig).values
        res = _exit_sim(d, m, max_hold, exit_rule, margin)
        if res is None:
            continue
        ret, exited, hold, ns = res
        n += len(ret)
        sum_ret += float(ret.sum())
        wins += int((ret > 0).sum())
        exit_n += int(exited.sum())
        sum_hold += float(hold.sum())
        no_stop_sum += float(ns.sum())
        no_stop_wins += int((ns > 0).sum())
        rets.extend(ret.tolist())
        exit_rets.extend(ret[exited].tolist())
        surv_rets.extend(ret[~exited].tolist())
    if n == 0:
        return {"signal": sig, "exit_rule": exit_rule, "max_hold": max_hold, "n": 0}

    def _avg(a):
        return float(np.mean(a)) if len(a) else None
    avg_ret = sum_ret / n
    no_stop_avg = no_stop_sum / n
    return {
        "signal": sig, "exit_rule": exit_rule, "max_hold": max_hold,
        "computed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n": n,
        "win": wins / n,
        "avg_ret": avg_ret,
        "median_ret": float(np.median(rets)),
        "avg_hold": sum_hold / n,
        "stop_rate": exit_n / n,
        "max_loss": float(min(rets)),
        "stopped": {"n": len(exit_rets), "avg_ret": _avg(exit_rets),
                    "win": float(np.mean(np.array(exit_rets) > 0)) if exit_rets else None},
        "survived": {"n": len(surv_rets), "avg_ret": _avg(surv_rets),
                     "win": float(np.mean(np.array(surv_rets) > 0)) if surv_rets else None},
        "no_stop": {"avg_ret": no_stop_avg, "win": no_stop_wins / n},
        "excess_vs_nostop": avg_ret - no_stop_avg,
        "win_improve": (wins / n) - (no_stop_wins / n),
        "hist": {"edges": [round(float(e), 4) for e in np.linspace(-0.30, 0.30, 31)],
                 "counts": np.histogram(rets, bins=np.linspace(-0.30, 0.30, 31))[0].tolist()},
    }


def get_effectiveness_exit(cache, sig, scan_time, exit_rule, margin=0.05):
    fp = os.path.join(EFF_DIR, f"{sig}_{exit_rule}.json")
    if os.path.exists(fp):
        try:
            with open(fp, encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("scan_time") == scan_time:
                return cached, True
        except Exception:
            pass
    result = event_study_exit(cache, sig, exit_rule, margin=margin)
    result["scan_time"] = scan_time
    try:
        with open(fp, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False)
    except Exception:
        pass
    return result, False


def get_benchmark(cache, scan_time):
    fp = os.path.join(EFF_DIR, "_benchmark.json")
    if os.path.exists(fp):
        try:
            with open(fp, encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("scan_time") == scan_time:
                return cached["data"], True
        except Exception:
            pass
    data = benchmark(cache)
    try:
        with open(fp, "w", encoding="utf-8") as f:
            json.dump({"scan_time": scan_time, "data": data}, f, ensure_ascii=False)
    except Exception:
        pass
    return data, False
