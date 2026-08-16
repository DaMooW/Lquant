# -*- coding: utf-8 -*-
"""
Lquant · A股全市场选股器后端服务(纯标准库,零第三方依赖)
用法: python3 app.py [端口, 默认8787]
"""
import os
import json
import time
import pickle
import threading
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import scan  # 复用 add_indicators / signals_for / signals_at / forward_from
import effectiveness
import market
import positions

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
STATIC = os.path.join(BASE, "static")
SIGNALS_JSON = os.path.join(DATA, "signals.json")
CACHE_PKL = os.path.join(DATA, "market_cache.pkl")
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8787

_lock = threading.Lock()
_cache = None
_cache_mtime = 0.0
_scan_proc = None
_dates = None
_replay_cache = {}          # date -> signals list
_replay_lock = threading.Lock()


def get_signals():
    if not os.path.exists(SIGNALS_JSON):
        return {"scan_time": None, "total": 0, "signals": []}
    with open(SIGNALS_JSON, encoding="utf-8") as f:
        return json.load(f)


def get_cache():
    global _cache, _cache_mtime
    mtime = os.path.getmtime(CACHE_PKL) if os.path.exists(CACHE_PKL) else 0
    with _lock:
        if _cache is None or mtime > _cache_mtime:
            with open(CACHE_PKL, "rb") as f:
                _cache = pickle.load(f)
            _cache_mtime = mtime
        return _cache


def stock_payload(code, date=None):
    cache = get_cache()
    item = cache.get(code)
    if not item:
        return None
    name, d = item
    if date:
        d = d[d["date"] <= date]
        if len(d) < 60:
            return None
    n = min(len(d), 300)
    tail = d.iloc[-n:]
    def arr(col):
        v = tail[col].values
        return [None if (isinstance(x, float) and x != x) else round(float(x), 3) for x in v]
    return {
        "code": code,
        "name": name,
        "date": tail["date"].tolist(),
        "open": arr("open"), "high": arr("high"), "low": arr("low"), "close": arr("close"),
        "volume": arr("volume"),
        "sup": arr("sup_vol"), "vwap60": arr("vwap60"), "vwap250": arr("vwap250"),
        "flow_s": arr("flow_s"), "flow_a": arr("flow_a"),
        "senti": arr("senti"), "band": arr("band"),
        "volratio": arr("volratio"),
    }


def available_dates():
    global _dates
    if _dates is None:
        cache = get_cache()
        ds = set()
        for name, d in cache.values():
            ds.update(d["date"].tolist())
        _dates = sorted(ds)
    return _dates


def replay(date):
    dates = available_dates()
    eff = None
    for x in dates:
        if x <= date:
            eff = x
        else:
            break
    if eff is None:
        return {"date": date, "total": 0, "signals": [], "error": "该日期前无数据"}
    with _replay_lock:
        if eff in _replay_cache:
            signals = _replay_cache[eff]
        else:
            cache = get_cache()
            signals = []
            for code, (name, d) in cache.items():
                # 缓存里已存全量指标列,直接取 eff 当日那一行,无需重算
                s = scan.signals_at(d, code, name, eff)
                if s is not None:
                    s.update(scan.forward_from(d, eff))   # 附未来N日收益(针对该池的有效性)
                    signals.append(s)
            signals.sort(key=lambda x: (-x["score"], -(x["volratio"] or 0), -(x["pct"] or 0)))
            if len(_replay_cache) > 10:
                _replay_cache.clear()
            _replay_cache[eff] = signals
    return {"date": eff, "total": len(signals), "signals": signals}


def start_scan():
    global _scan_proc
    if _scan_proc is not None and _scan_proc.poll() is None:
        return False
    _scan_proc = subprocess.Popen(
        [sys.executable, os.path.join(BASE, "scan.py")],
        stdout=open(os.path.join(DATA, "scan.log"), "a"),
        stderr=subprocess.STDOUT)
    return True


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def do_GET(self):
        from urllib.parse import urlparse, parse_qs
        pr = urlparse(self.path)
        path = pr.path
        qs = parse_qs(pr.query)
        try:
            if path == "/" or path == "/index.html":
                fp = os.path.join(STATIC, "index.html")
                self._send(200, open(fp, "rb").read(), "text/html; charset=utf-8")
            elif path == "/api/signals":
                self._json(get_signals())
            elif path == "/api/status":
                running = _scan_proc is not None and _scan_proc.poll() is None
                self._json({"running": running, "signals": get_signals()["scan_time"]})
            elif path == "/api/dates":
                ds = available_dates()
                self._json({"min": ds[0], "max": ds[-1], "count": len(ds)})
            elif path == "/api/market":
                data, ready = market.ensure(get_signals().get("scan_time"))
                self._json({"ready": ready, "data": data or {}})
            elif path == "/api/positions":
                rows = positions.status(get_cache())
                STRONG = {"跌破放量支撑线", "支撑价下移≥5%", "跌破动态成本线", "资金转空",
                          "回撤15%兜底", "跌破买入以来最低", "持有已满20日(超跌·考虑减仓)",
                          "持有已满30日(超跌·到期离场)"}
                alert_n = sum(1 for r in rows if any(s in STRONG for s in r["signals"]))
                self._json({"positions": rows, "alert": alert_n})
            elif path == "/api/replay":
                date = (qs.get("date") or [""])[0]
                self._json(replay(date))
            elif path == "/api/effectiveness":
                sig = (qs.get("sig") or [""])[0]
                if sig not in effectiveness.SIGNALS:
                    self._json({"error": "未知信号", "signals": effectiveness.SIGNALS}, 400)
                    return
                scan_time = get_signals().get("scan_time")
                cache = get_cache()
                force = (qs.get("refresh") or [""])[0] == "1"
                mode = (qs.get("mode") or ["hold"])[0]
                if mode in ("stop", "supdrop"):
                    result, cached = effectiveness.get_effectiveness_exit(
                        cache, sig, scan_time, exit_rule=mode)
                else:
                    result, cached = effectiveness.get_effectiveness(cache, sig, scan_time, force=force)
                bench, _ = effectiveness.get_benchmark(cache, scan_time)
                self._json({"result": result, "benchmark": bench, "cached": cached,
                            "signals": effectiveness.SIGNALS})
            elif path.startswith("/api/stock/"):
                code = path.rsplit("/", 1)[-1]
                date = (qs.get("date") or [None])[0]
                payload = stock_payload(code, date)
                if payload is None:
                    self._json({"error": "not found"}, 404)
                else:
                    self._json(payload)
            else:
                self._json({"error": "not found"}, 404)
        except Exception as e:
            self._json({"error": str(e)}, 500)

    def do_POST(self):
        path = self.path.split("?")[0]
        body = {}
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            body = {}
        if path == "/api/rescan":
            ok = start_scan()
            self._json({"started": ok})
        elif path == "/api/positions":
            need = ["code", "date", "price", "lots"]
            if not all(k in body for k in need):
                self._json({"error": "缺字段: code/date/price/lots"}, 400)
                return
            try:
                pos = positions.add({
                    "code": str(body["code"]).strip(),
                    "name": str(body.get("name", "")).strip(),
                    "date": str(body["date"]).strip(),
                    "price": float(body["price"]),
                    "lots": int(body["lots"]),
                    "note": str(body.get("note", ""))[:100],
                    "hits": [str(h) for h in (body.get("hits") or [])][:10],
                })
                self._json({"ok": True, "position": pos})
            except Exception as e:
                self._json({"error": str(e)}, 400)
        elif path == "/api/positions/delete":
            pid = body.get("id")
            if pid is None:
                self._json({"error": "缺 id"}, 400)
                return
            positions.delete(pid)
            self._json({"ok": True})
        else:
            self._json({"error": "not found"}, 404)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    # 预热全市场指数序列(后台线程,不影响服务启动)
    threading.Thread(target=lambda: market.ensure(get_signals().get("scan_time")),
                     daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Lquant 选股器已启动: http://127.0.0.1:{PORT}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
