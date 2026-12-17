"""基础财务数据：PE（动态/静态/TTM）与每股收益，含 point-in-time 历史。

口径（2026-12-17 总裁定）：
- 剔除 PE 为负与每股收益为负。Yahoo 的 trailingPE 在亏损时给空值而非
  负数，只查 PE<0 会漏掉亏损股，故以每股收益符号为准一票剔除：
  EPS(TTM)、EPS(预测)、最近财年 EPS 任一 <=0 或缺失即剔除。
- PE(TTM) = 现价 / EPS(TTM)；PE(静态) = 现价 / 最近完整财年 EPS；
  PE(动态) = Yahoo forwardPE（分析师预测口径，无历史序列，只给当前值）。
- 历史事件过滤用信号日当时已披露的 EPS（point-in-time），不用今天的
  财务回筛过去，避免前视偏差。美股 EPS 历史来自 SEC EDGAR
  （EarningsPerShareDiluted，带真实披露日 filed）；港股来自 Yahoo
  利润表（净利润/股数推算 EPS），披露日以报告期结束+滞后近似
  （年报 +90 天，半年报/季报 +60 天）。

财务一个季度才变一次：结果缓存到 data/fundamentals_cache.json，
7 天内复用（只补缺失代码），过期全量刷新。缓存随 workflow 提交回仓库。
"""
from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger("fundamentals")

ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = ROOT / "data" / "fundamentals_cache.json"
CACHE_MAX_AGE_DAYS = 7
MIN_COVERAGE = 0.70        # 财务可判定覆盖率低于此值则本次跳过过滤（防数据源故障清空信号）
YF_THREADS = 6
EDGAR_UA = {"User-Agent": "QuantScreener research wenfeng-tech@example.com"}
HK_ANNUAL_LAG = 90         # 港股年报披露滞后近似（天）
HK_INTERIM_LAG = 60        # 港股半年报/季报披露滞后近似（天）


# ---------------------------------------------------------------- 缓存

def _load_cache() -> dict:
    if CACHE_PATH.exists():
        try:
            return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}
    return {}


def _save_cache(cache: dict) -> None:
    CACHE_PATH.parent.mkdir(exist_ok=True)
    CACHE_PATH.write_text(
        json.dumps(cache, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8")


def _cache_fresh(cache: dict) -> bool:
    ts = cache.get("generated_at") or ""
    try:
        gen = datetime.strptime(ts, "%Y-%m-%d %H:%M UTC").replace(
            tzinfo=timezone.utc)
    except ValueError:
        return False
    return datetime.now(timezone.utc) - gen < timedelta(days=CACHE_MAX_AGE_DAYS)


# ---------------------------------------------------------------- Yahoo 当前值

def _yf_info_one(ticker: str) -> dict:
    import yfinance as yf
    out = {"pe_dyn": None, "eps_ttm": None, "eps_fwd": None,
           "sector": None, "industry": None}
    for attempt in range(2):
        try:
            info = yf.Ticker(ticker).info or {}
            out["pe_dyn"] = info.get("forwardPE")
            out["eps_ttm"] = info.get("epsTrailingTwelveMonths")
            out["eps_fwd"] = info.get("epsForward")
            out["sector"] = info.get("sector")
            out["industry"] = info.get("industry")
            if out["eps_ttm"] is not None:
                break
        except Exception:  # noqa: BLE001
            time.sleep(1.0 * (attempt + 1))
    return out


def _yf_eps_history_hk(ticker: str) -> tuple[list, list]:
    """港股 EPS 历史：Yahoo 利润表 净利润/股数 推算。
    返回 (eps_q, eps_a)，元素 [报告期结束, 披露日近似, EPS, 覆盖月数]。"""
    import yfinance as yf
    tk = yf.Ticker(ticker)
    eps_q: list = []
    eps_a: list = []

    def extract(stmt, bs, lag_days: int, months: int) -> list:
        # 港股利润表无股数行，股数取同期资产负债表 Ordinary Shares Number
        rows = []
        if stmt is None or not len(stmt):
            return rows
        idx = [str(i) for i in stmt.index]
        ni_rows = [r for r in ("Diluted NI Availto Com Stockholders",
                               "Net Income Common Stockholders", "Net Income")
                   if r in idx]
        if not ni_rows:
            return rows
        shares: dict[str, float] = {}
        if bs is not None and len(bs):
            sh_row = next((r for r in bs.index if str(r) in
                           ("Ordinary Shares Number", "Share Issued")), None)
            if sh_row:
                for col in bs.columns:
                    try:
                        v = float(bs.loc[sh_row, col])
                    except (TypeError, ValueError):
                        continue
                    if v == v and v > 0:
                        shares[pd.Timestamp(col).date().isoformat()] = v
        if not shares:
            return rows
        share_dates = sorted(shares)
        for col in stmt.columns:
            end = pd.Timestamp(col).date()
            ni = None
            for r in ni_rows:  # 稀释口径优先，缺失年份退普通净利润
                try:
                    v = float(stmt.loc[r, col])
                except (TypeError, ValueError):
                    continue
                if v == v:
                    ni = v
                    break
            if ni is None:
                continue
            key = end.isoformat()
            sh = shares.get(key)
            if sh is None:  # 取不晚于报告期的最近股数
                prior = [d for d in share_dates if d <= key]
                sh = shares[prior[-1]] if prior else shares[share_dates[0]]
            filed = end + timedelta(days=lag_days)
            rows.append([key, filed.isoformat(), round(ni / sh, 4), months])
        return rows

    try:
        eps_a = extract(tk.income_stmt, tk.balance_sheet, HK_ANNUAL_LAG, 12)
    except Exception:  # noqa: BLE001
        pass
    try:
        # 港股季报多为半年报（2 列/年）；覆盖月数按相邻报告期间隔估
        q = extract(tk.quarterly_income_stmt, tk.quarterly_balance_sheet,
                    HK_INTERIM_LAG, 6)
        ends = sorted(r[0] for r in q)
        if len(ends) >= 2:
            gap = (date.fromisoformat(ends[-1])
                   - date.fromisoformat(ends[-2])).days
            months = 3 if gap < 120 else 6
            for r in q:
                r[3] = months
        eps_q = q
    except Exception:  # noqa: BLE001
        pass
    return eps_q, eps_a


# ---------------------------------------------------------------- EDGAR 美股 EPS 历史

_CIK_MAP: dict[str, str] | None = None
_EDGAR_LOCK = threading.Lock()
_EDGAR_LAST = 0.0


def _edgar_get(url: str) -> requests.Response:
    """EDGAR 公平访问限速：全局间隔 >=0.12s（约 8 次/秒）。"""
    global _EDGAR_LAST
    with _EDGAR_LOCK:
        wait = 0.12 - (time.time() - _EDGAR_LAST)
        if wait > 0:
            time.sleep(wait)
        _EDGAR_LAST = time.time()
    return requests.get(url, headers=EDGAR_UA, timeout=60)


def _cik_map() -> dict[str, str]:
    global _CIK_MAP
    if _CIK_MAP is None:
        r = _edgar_get("https://www.sec.gov/files/company_tickers.json")
        r.raise_for_status()
        _CIK_MAP = {}
        for row in r.json().values():
            _CIK_MAP[str(row["ticker"]).upper()] = str(row["cik_str"]).zfill(10)
    return _CIK_MAP


def _edgar_eps_history(ticker: str) -> tuple[list, list]:
    """美股稀释 EPS 历史（EDGAR，真实披露日）。
    返回 (eps_q, eps_a)，元素 [报告期结束, 披露日, EPS, 覆盖月数]。"""
    cik = _cik_map().get(ticker.replace("-", ".").upper()) \
        or _cik_map().get(ticker.upper())
    if not cik:
        return [], []
    entries: list = []
    for concept in ("EarningsPerShareDiluted", "EarningsPerShareBasic"):
        try:
            r = _edgar_get(
                f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik}"
                f"/us-gaap/{concept}.json")
            if r.status_code != 200:
                continue
            units = (r.json().get("units") or {})
            entries = units.get("USD/shares") or next(
                iter(units.values()), [])
            if entries:
                break
        except Exception:  # noqa: BLE001
            continue
    q_by_end: dict[str, list] = {}
    a_by_end: dict[str, list] = {}
    for e in entries:
        try:
            start = date.fromisoformat(e["start"])
            end = date.fromisoformat(e["end"])
            filed = e["filed"]
            val = float(e["val"])
        except (KeyError, TypeError, ValueError):
            continue
        days = (end - start).days
        if 75 <= days <= 105:
            bucket, months = q_by_end, 3
        elif 340 <= days <= 390:
            bucket, months = a_by_end, 12
        else:
            continue  # YTD 累计口径不用
        cur = bucket.get(e["end"])
        if cur is None or filed > cur[1]:  # 同报告期取最新披露（重述优先）
            bucket[e["end"]] = [e["end"], filed, round(val, 4), months]
    eps_q = [q_by_end[k] for k in sorted(q_by_end)]
    eps_a = [a_by_end[k] for k in sorted(a_by_end)]
    # 只留近 6 年，控制缓存体积
    floor = (date.today() - timedelta(days=6 * 366)).isoformat()
    return ([r for r in eps_q if r[0] >= floor],
            [r for r in eps_a if r[0] >= floor])


# ---------------------------------------------------------------- 抓取入口

def _fetch_one(market: str, ticker: str) -> dict:
    fund = _yf_info_one(ticker)
    if market == "US":
        eps_q, eps_a = _edgar_eps_history(ticker)
    else:
        eps_q, eps_a = _yf_eps_history_hk(ticker)
        time.sleep(0.3)   # 港股 Yahoo 调用密集，限速防 429
    fund["eps_q"] = sorted(eps_q)
    fund["eps_a"] = sorted(eps_a)
    fund["eps_annual"] = fund["eps_a"][-1][2] if fund["eps_a"] else None
    if fund["eps_ttm"] is None:
        fund["eps_ttm"] = pit_eps_ttm(fund, date.today().isoformat())
    return fund


def get_fundamentals(market: str, tickers: list[str]) -> dict[str, dict]:
    """返回 {ticker: fund}。缓存新鲜时只补缺失，过期全量刷新。"""
    cache = _load_cache()
    book: dict = cache.get(market) or {}
    fresh = _cache_fresh(cache)
    todo = [t for t in tickers if t not in book] if fresh else list(tickers)
    # 板块回填：旧缓存无 sector 时只补 info 一项，不重抓财务全套
    sector_todo = [t for t in tickers
                   if t in book and not book[t].get("sector")] if fresh else []
    if sector_todo:
        log.info("[%s] 板块回填 %d 只…", market, len(sector_todo))
        threads = YF_THREADS if market == "US" else 4
        with ThreadPoolExecutor(max_workers=threads) as ex:
            futs = {ex.submit(_yf_info_one, t): t for t in sector_todo}
            for fut in as_completed(futs):
                t = futs[fut]
                try:
                    info = fut.result()
                    book[t]["sector"] = info.get("sector")
                    book[t]["industry"] = info.get("industry")
                except Exception:  # noqa: BLE001
                    book[t]["sector"] = None
                    book[t]["industry"] = None
        cache[market] = book
        _save_cache(cache)
    if todo:
        log.info("[%s] 财务数据抓取 %d 只（缓存%s）…", market, len(todo),
                 "新鲜补缺" if fresh else "过期全量")
        done = 0
        # 港股每只 5 次 Yahoo 调用（info+四张表），并发降档防限流
        threads = YF_THREADS if market == "US" else 4
        with ThreadPoolExecutor(max_workers=threads) as ex:
            futs = {ex.submit(_fetch_one, market, t): t for t in todo}
            for fut in as_completed(futs):
                t = futs[fut]
                try:
                    book[t] = fut.result()
                except Exception as e:  # noqa: BLE001
                    log.debug("[%s] %s 财务抓取异常: %s", market, t, e)
                    book[t] = {"pe_dyn": None, "eps_ttm": None,
                               "eps_fwd": None, "eps_annual": None,
                               "eps_q": [], "eps_a": []}
                done += 1
                if done % 200 == 0:
                    log.info("[%s] 财务进度 %d/%d", market, done, len(todo))
        cache[market] = book
        if not fresh:
            cache["generated_at"] = datetime.now(timezone.utc).strftime(
                "%Y-%m-%d %H:%M UTC")
        _save_cache(cache)
    else:
        log.info("[%s] 财务数据用缓存（%s）", market,
                 cache.get("generated_at"))
    return {t: book[t] for t in tickers if t in book}


# ---------------------------------------------------------------- 判定口径

def _pos(v) -> bool:
    return v is not None and v == v and float(v) > 0


def current_pass(fund: dict | None) -> bool:
    """当前信号财务门槛：EPS(TTM)、EPS(预测/动态PE)、最近财年 EPS 全正。"""
    if not fund:
        return False
    if not _pos(fund.get("eps_ttm")):
        return False
    if not _pos(fund.get("eps_annual")):
        return False
    if fund.get("eps_fwd") is not None:
        return _pos(fund["eps_fwd"])
    return _pos(fund.get("pe_dyn"))


def determinable(fund: dict | None) -> bool:
    """财务数据是否足够判定（用于覆盖率保护）。"""
    return bool(fund) and fund.get("eps_ttm") is not None \
        and fund.get("eps_annual") is not None


def pit_eps_ttm(fund: dict, asof: str) -> float | None:
    """截至 asof 已披露的最近 12 个月 EPS 合计（point-in-time）。"""
    rows = [r for r in fund.get("eps_q") or [] if r[1] <= asof]
    rows.sort(key=lambda r: r[0], reverse=True)
    total, months, last_end = 0.0, 0, None
    for end, _filed, val, m in rows:
        if last_end is not None:
            gap = (date.fromisoformat(last_end)
                   - date.fromisoformat(end)).days
            if gap > 200:      # 报告期不连续，转半年报组合/年报口径
                break
        total += val
        months += m
        last_end = end
        if months >= 12:
            return round(total, 4)
    # 半年报口径：TTM = 最近年报 + 最新半年报 - 上年同期半年报
    annual = pit_annual_eps(fund, asof)
    if annual is not None and rows and rows[0][3] == 6:
        latest = rows[0]
        prior_end = (date.fromisoformat(latest[0])
                     - timedelta(days=365)).isoformat()
        prior = next((r for r in rows
                      if abs((date.fromisoformat(r[0])
                              - date.fromisoformat(prior_end)).days) <= 31),
                     None)
        if prior is not None:
            return round(annual + latest[2] - prior[2], 4)
    # 季报不足 12 个月时退到最近已披露年报 EPS
    return annual


def pit_annual_eps(fund: dict, asof: str) -> float | None:
    rows = [r for r in fund.get("eps_a") or [] if r[1] <= asof]
    if not rows:
        return None
    return max(rows, key=lambda r: r[0])[2]


def pit_pass(fund: dict | None, asof: str) -> bool:
    """历史事件财务门槛：信号日当时已披露 EPS(TTM) 与财年 EPS 全正。"""
    if not fund:
        return False
    return _pos(pit_eps_ttm(fund, asof)) and _pos(pit_annual_eps(fund, asof))


# ---------------------------------------------------------------- 前端数据块

def _clamp_pe(v: float | None) -> float | None:
    if v is None or v != v:
        return None
    return round(max(-300.0, min(300.0, v)), 1)


def build_fund_block(fund: dict, df: pd.DataFrame) -> dict:
    """前端财务面板数据：当前值 + 近三年周频 PE 趋势 + EPS 报告期序列。"""
    close = float(df["close"].iloc[-1])
    eps_ttm = fund.get("eps_ttm")
    eps_annual = fund.get("eps_annual")
    block = {
        "pe_dyn": _clamp_pe(fund.get("pe_dyn")),
        "pe_static": _clamp_pe(close / eps_annual) if eps_annual else None,
        "pe_ttm": _clamp_pe(close / eps_ttm) if eps_ttm else None,
        "eps_ttm": round(eps_ttm, 2) if eps_ttm is not None else None,
        "eps_fwd": round(fund["eps_fwd"], 2)
                   if fund.get("eps_fwd") is not None else None,
        "eps_annual": round(eps_annual, 2)
                      if eps_annual is not None else None,
    }
    # 近三年周频趋势：每周最后一个交易日收盘 ÷ 当时已披露 EPS
    weekly = df["close"].resample("W-FRI").last().dropna().tail(157)
    dates, pe_ttm_trend, pe_static_trend = [], [], []
    for ts, px in weekly.items():
        d = ts.strftime("%Y-%m-%d")
        ttm = pit_eps_ttm(fund, d)
        ann = pit_annual_eps(fund, d)
        dates.append(d)
        pe_ttm_trend.append(_clamp_pe(px / ttm) if ttm else None)
        pe_static_trend.append(_clamp_pe(px / ann) if ann else None)
    block["trend_dates"] = dates
    block["pe_ttm_trend"] = pe_ttm_trend
    block["pe_static_trend"] = pe_static_trend
    floor = (date.today() - timedelta(days=3 * 366)).isoformat()
    points = [[r[0], r[2]] for r in fund.get("eps_q") or [] if r[0] >= floor]
    if len(points) < 4:   # 港股季报稀疏时并入年报点
        seen = {p[0] for p in points}
        points += [[r[0], r[2]] for r in fund.get("eps_a") or []
                   if r[0] >= floor and r[0] not in seen]
        points.sort()
    block["eps_points"] = points
    return block
