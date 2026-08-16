# -*- coding: utf-8 -*-
"""我的持仓: 本地记录 + 体系卖出信号检测"""
import os
import json
import time
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
POS_FILE = os.path.join(DATA, "positions.json")
os.makedirs(DATA, exist_ok=True)


def load():
    if not os.path.exists(POS_FILE):
        return []
    try:
        with open(POS_FILE, encoding="utf-8") as f:
            return json.load(f).get("positions", [])
    except Exception:
        return []


def save(positions):
    with open(POS_FILE, "w", encoding="utf-8") as f:
        json.dump({"positions": positions}, f, ensure_ascii=False, indent=1)


def add(pos):
    positions = load()
    pos["id"] = int(time.time() * 1000)
    pos.setdefault("hits", [])
    positions.append(pos)
    save(positions)
    return pos


def delete(pid):
    positions = [p for p in load() if p.get("id") != pid]
    save(positions)
    return len(positions)


OVERSOLD_TAGS = {"情绪洼地", "120日低吸"}
TREND_TAGS = {"四维共振", "成本线走牛", "资金堆量", "今日放量", "放量突破", "放量支撑", "支撑上移"}


def sell_signals(d, pos):
    """按买入信号类型匹配卖出规则,返回 (信号列表, 持有交易日数, 是否超跌口径)"""
    hits = set(pos.get("hits") or [])
    oversold = bool(hits & OVERSOLD_TAGS)
    trend = bool(hits & TREND_TAGS)
    row = d.iloc[-1]
    close = row["close"]
    out = []
    d2 = d[d["date"] >= pos["date"]]
    days = int(len(d2))
    # --- 通用: 回撤15%兜底(买入以来收盘峰值 × 0.85) ---
    if len(d2) >= 2:
        peak = float(d2["close"].max())
        if close < peak * 0.85:
            out.append("回撤15%兜底")
    if trend or (not oversold):
        # --- 趋势口径(未标注买入信号的也按此处理) ---
        sup = row["sup_vol"]
        if np.isfinite(sup) and close < sup:
            out.append("跌破放量支撑线")
        if len(d) >= 2:
            psup = d["sup_vol"].iloc[-2]
            if np.isfinite(sup) and np.isfinite(psup) and sup < psup * 0.95:
                out.append("支撑价下移≥5%")
        if np.isfinite(row["flow_s"]) and row["flow_s"] < 0:
            out.append("资金转空")
        if np.isfinite(row["vwap60"]) and close < row["vwap60"]:
            out.append("跌破动态成本线")
    if oversold:
        # --- 超跌口径: 到期/创新低/反弹修复 ---
        if days >= 30:
            out.append("持有已满30日(超跌·到期离场)")
        elif days >= 20:
            out.append("持有已满20日(超跌·考虑减仓)")
        if len(d2) >= 1 and close < float(d2["low"].min()):
            out.append("跌破买入以来最低(弱势延续)")
        if np.isfinite(row["vwap60"]) and close > row["vwap60"]:
            out.append("✓站上动态成本线(反弹修复·可止盈)")
    # --- 弱信号(两类口径都有) ---
    if np.isfinite(row["aroon"]) and row["aroon"] < 0:
        out.append("阿隆为负(弱)")
    return out, days, oversold


def status(cache):
    positions = load()
    rows = []
    for p in positions:
        code = p.get("code", "")
        item = cache.get(code)
        row = {"id": p.get("id"), "code": code, "name": p.get("name", ""),
               "date": p.get("date", ""), "price": p.get("price"), "lots": p.get("lots", 0),
               "note": p.get("note", ""), "hits": p.get("hits", []),
               "close": None, "pct": None, "pnl": None, "amount": None,
               "signals": [], "days": None, "sup": None, "vwap60": None}
        if item is None:
            row["signals"] = ["缓存无此股票"]
            rows.append(row)
            continue
        name, d = item
        row["name"] = name or p.get("name", "")
        try:
            sig, days, oversold = sell_signals(d, p)
            c = float(d["close"].iloc[-1])
            bp = float(p["price"])
            row["close"] = round(c, 2)
            row["pct"] = round(float(d["pct"].iloc[-1]), 2)
            row["pnl"] = round((c / bp - 1) * 100, 2)
            row["amount"] = round((c - bp) * int(p.get("lots", 0)) * 100, 0)
            row["signals"] = sig
            row["days"] = days
            row["oversold"] = oversold
            row["sup"] = round(float(d["sup_vol"].iloc[-1]), 2) if np.isfinite(d["sup_vol"].iloc[-1]) else None
            row["vwap60"] = round(float(d["vwap60"].iloc[-1]), 2) if np.isfinite(d["vwap60"].iloc[-1]) else None
        except Exception as e:
            row["signals"] = [f"计算失败: {e}"]
        rows.append(row)
    rows.sort(key=lambda r: -len(r["signals"]))
    return rows
