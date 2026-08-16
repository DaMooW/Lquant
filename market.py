# -*- coding: utf-8 -*-
"""全市场等权指数: 指数序列 + MA120/MA200 + 120日线上下穿标记 + 状态判定"""
import os
import json
import pickle
import threading

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(BASE, "data", "market_cache.pkl")
TENY_FILE = os.path.join(BASE, "data", "market_index_10y.json")

_lock = threading.Lock()
_state = {"scan_time": None, "data": None, "computing": False}


def _load_teny():
    """优先使用十年全历史指数(由十年样本矩阵导出);缺失时回退到800根缓存计算"""
    if os.path.exists(TENY_FILE):
        try:
            with open(TENY_FILE, encoding="utf-8") as f:
                data = json.load(f)
            if data.get("dates"):
                return data
        except Exception:
            pass
    return None


def _run(scan_time):
    try:
        data = compute(scan_time)
        with _lock:
            _state["data"] = data
            _state["scan_time"] = scan_time
    except Exception as e:
        print(f"[market] 计算失败: {e}", flush=True)
    finally:
        with _lock:
            _state["computing"] = False


def compute(scan_time):
    with open(CACHE, "rb") as f:
        cache = pickle.load(f)
    all_dates = set()
    for name, d in cache.values():
        all_dates.update(d["date"].tolist())
    dates = sorted(all_dates)
    date_idx = {dt: i for i, dt in enumerate(dates)}
    T = len(dates)
    N = len(cache)
    R = np.full((N, T), np.nan)
    for i, (code, (name, d)) in enumerate(cache.items()):
        L = len(d)
        idx = np.array([date_idx[dt] for dt in d["date"].tolist()])
        c = d["close"].values
        ret = np.zeros(L)
        ret[1:] = c[1:] / c[:-1] - 1
        R[i, idx] = ret
    bench = np.zeros(T)
    for t in range(T):
        v = R[:, t]
        ok = ~np.isnan(v)
        if ok.any():
            bench[t] = v[ok].mean()
    index = np.cumprod(1 + bench) * 100          # 起点=100
    ma120 = pd.Series(index).rolling(120).mean().values
    ma200 = pd.Series(index).rolling(200).mean().values

    # 120日线上下穿(前后均有值的日子才算)
    valid = ~np.isnan(ma120)
    prev_valid = np.concatenate([[False], valid[:-1]])
    above = index > ma120
    cross_up = above & ~np.concatenate([[False], above[:-1]]) & prev_valid
    cross_dn = ~above & np.concatenate([[False], above[:-1]]) & prev_valid
    crosses = []
    for t in range(T):
        if cross_up[t]:
            crosses.append({"date": dates[t], "type": "up", "idx": round(float(index[t]), 2)})
        elif cross_dn[t]:
            crosses.append({"date": dates[t], "type": "down", "idx": round(float(index[t]), 2)})

    last = index[-1]
    return {
        "scan_time": scan_time,
        "dates": dates,
        "index": [round(float(v), 2) for v in index],
        "ma120": [None if np.isnan(v) else round(float(v), 2) for v in ma120],
        "ma200": [None if np.isnan(v) else round(float(v), 2) for v in ma200],
        "crosses120": crosses,
        "state": {
            "vs120": "above" if last > ma120[-1] else "below",
            "vs200": "above" if last > ma200[-1] else "below",
            "dist120": round(float(last / ma120[-1] - 1) * 100, 2),
            "dist200": round(float(last / ma200[-1] - 1) * 100, 2),
        },
    }


def ensure(scan_time):
    """返回 (data, ready); 十年序列存在则直接返回, 否则按800根缓存后台计算"""
    d = _load_teny()
    if d is not None:
        return d, True
    with _lock:
        if _state["data"] is not None and _state["scan_time"] == scan_time:
            return _state["data"], True
        if not _state["computing"]:
            _state["computing"] = True
            threading.Thread(target=_run, args=(scan_time,), daemon=True).start()
        return _state["data"], False
