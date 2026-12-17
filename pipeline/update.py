"""主入口：构建股票池 -> 下载行情 -> 检测信号 -> 生成 docs/data.js。

用法：
    python -m pipeline.update --market all   # 美股+港股
    python -m pipeline.update --market hk    # 仅港股（港股收盘后运行）
    python -m pipeline.update --market us    # 仅美股（美股收盘后运行）

幂等合并：只更新指定市场的数据块，保留 data.js 中另一市场的既有结果。
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from . import fundamentals, quotes, signals
from .universe import get_universe

log = logging.getLogger("update")

ROOT = Path(__file__).resolve().parent.parent
DATA_JS = ROOT / "app" / "data.js"

MIN_SUCCESS_RATE = 0.80   # 行情下载成功率低于此值则不更新（保留旧数据）
SERIES_DAYS = 130         # 输出序列长度（交易日）

MARKET_LABEL = {
    "US": "美股 · 罗素1000",
    "HK": "港股 · 市值≥100亿港元",
}
# 当地时区与收盘确认时间（收盘 16:00 + 20 分钟数据落定缓冲）
MARKET_TZ = {"US": "America/New_York", "HK": "Asia/Hong_Kong"}
CLOSE_CONFIRM = (16, 20)


def drop_incomplete_today(market: str, data: dict[str, pd.DataFrame]) -> None:
    """当地收盘前运行时，剔除当日未完成的半成品 K 线。
    仅在最后一根 bar 的日期等于当地今天且现在未到收盘确认点时触发。"""
    now = datetime.now(ZoneInfo(MARKET_TZ[market]))
    if (now.hour, now.minute) >= CLOSE_CONFIRM:
        return
    today = now.date()
    dropped = 0
    for t in list(data):
        df = data[t]
        if len(df) and df.index[-1].date() == today:
            data[t] = df.iloc[:-1]
            dropped += 1
    if dropped:
        log.info("[%s] 当地尚未收盘确认，剔除当日半成品 bar: %d 只", market, dropped)


def _round_px(v: float) -> float:
    if v >= 100:
        return round(v, 2)
    if v >= 1:
        return round(v, 3)
    return round(v, 4)


def build_series(df: pd.DataFrame) -> dict:
    """输出前端图表所需的最近 SERIES_DAYS 个交易日序列。"""
    sub = df.tail(SERIES_DAYS)
    rsi = signals.wilder_rsi(df["close"]).tail(SERIES_DAYS)
    dates = sub.index.strftime("%Y-%m-%d").tolist()
    ohlc = [
        [_round_px(o), _round_px(c), _round_px(l), _round_px(h)]
        for o, c, l, h in zip(sub["open"], sub["close"], sub["low"], sub["high"])
    ]
    return {
        "dates": dates,
        "ohlc": ohlc,
        "close": [_round_px(v) for v in sub["close"]],
        "vol": [int(v) for v in sub["volume"]],
        "rsi": [None if pd.isna(v) else round(float(v), 1) for v in rsi],
    }


def run_market(market: str) -> dict | None:
    """跑一个市场的完整筛选，返回 data.js 中该市场的数据块。"""
    uni = get_universe(market)
    tickers = uni["ticker"].tolist()
    exchanges = (uni.set_index("ticker")["exchange"].to_dict()
                 if "exchange" in uni.columns else None)
    log.info("[%s] 股票池 %d 只，开始下载行情…", market, len(tickers))
    data, failed = quotes.download_quotes(market, tickers, exchanges)
    rate = len(data) / max(1, len(tickers))
    log.info("[%s] 行情成功率 %.1f%% (%d/%d)",
             market, rate * 100, len(data), len(tickers))
    if rate < MIN_SUCCESS_RATE:
        log.error("[%s] 成功率低于 %.0f%%，放弃本次更新", market,
                  MIN_SUCCESS_RATE * 100)
        return None

    drop_incomplete_today(market, data)
    info = uni.set_index("ticker")
    # 对齐市场截止日：以众数交易日为准，截断个别股票多出的尾盘/脏数据
    last_days = [df.index[-1] for df in data.values()]
    if last_days:
        modal_day = pd.Series(last_days).dt.normalize().mode().iloc[0]
        for t in list(data):
            df = data[t]
            if df.index[-1].normalize() > modal_day:
                data[t] = df[df.index.normalize() <= modal_day]
    # 财务过滤（2026-12-17 总裁定）：PE/每股收益为负剔除。
    # 当前信号查当前 EPS 符号；历史事件查信号日当时已披露 EPS
    # （point-in-time），不用今天的财务回筛过去。覆盖率不足时
    # 本次跳过过滤，防数据源故障把信号清空。
    fund_book = fundamentals.get_fundamentals(market, list(data))
    determinable = sum(1 for t in data
                       if fundamentals.determinable(fund_book.get(t)))
    fund_on = determinable >= fundamentals.MIN_COVERAGE * max(1, len(data))
    fund_excluded = sum(1 for t in data
                        if not fundamentals.current_pass(fund_book.get(t)))
    log.info("[%s] 财务覆盖 %d/%d，过滤%s，剔除 %d 只",
             market, determinable, len(data),
             "启用" if fund_on else "跳过（覆盖不足）",
             fund_excluded if fund_on else 0)

    out_signals: list[dict] = []
    series: dict[str, dict] = {}
    fund_blocks: dict[str, dict] = {}
    cutoff = ""
    for df in data.values():
        last = df.index[-1].strftime("%Y-%m-%d")
        if last > cutoff:
            cutoff = last
    # 历史成功率事件窗口：近 2 年（行情已拉 4 年供财务趋势，
    # 成功率窗口不变，保持与旧口径可比）。
    sr_floor = (pd.Timestamp(cutoff) - pd.Timedelta(days=730)
                ).strftime("%Y-%m-%d") if cutoff else ""
    # 历史成功率（固定 5 日口径回测）：扫全部股票的历史事件，
    # 不只当前有信号的股票；口径见 signals.historical_events。
    sr_win = 0
    sr_n = 0
    sr_score_sum = 0.0
    sr_gmax_sum = 0.0
    sr_tfirst_sum = 0
    sr_from = ""
    sr_to = ""
    # 子集评分（比信号质量）与月度评分（比时间），2026-12-17 总裁定
    sr_sub = {k: [0, 0.0, 0] for k in
              ("weekly", "nowk", "lift_lo", "lift_mid", "lift_hi")}
    sr_months: dict[str, list] = {}
    for t, df in data.items():
        fund = fund_book.get(t)
        try:
            for ev in signals.historical_events(df):
                if ev["d2"] < sr_floor:
                    continue
                if fund_on and not fundamentals.pit_pass(fund, ev["d2"]):
                    continue
                sr_n += 1
                sr_win += 1 if ev["win"] else 0
                sr_score_sum += ev["score"]
                sr_gmax_sum += ev["gmax"]
                if ev["tfirst"]:
                    sr_tfirst_sum += ev["tfirst"]
                if not sr_from or ev["d2"] < sr_from:
                    sr_from = ev["d2"]
                if ev["d2"] > sr_to:
                    sr_to = ev["d2"]
                keys = ["weekly" if ev["weekly"] else "nowk",
                        "lift_lo" if ev["lift"] < 5 else
                        "lift_mid" if ev["lift"] < 10 else "lift_hi"]
                for k in keys:
                    sr_sub[k][0] += 1
                    sr_sub[k][1] += ev["score"]
                    sr_sub[k][2] += 1 if ev["win"] else 0
                mo = sr_months.setdefault(ev["d2"][:7], [0, 0.0])
                mo[0] += 1
                mo[1] += ev["score"]
        except Exception as e:  # noqa: BLE001
            log.debug("[%s] %s 历史事件扫描异常: %s", market, t, e)
        try:
            sig = signals.detect_stock(df)
        except Exception as e:  # noqa: BLE001
            log.debug("[%s] %s 检测异常: %s", market, t, e)
            continue
        if sig is None:
            continue
        if fund_on and not fundamentals.current_pass(fund):
            continue
        row = info.loc[t]
        sig["ticker"] = t
        sig["name"] = str(row["name"])
        sig["sector"] = (fund or {}).get("sector") or ""
        tail = df.iloc[-252:]
        sig["hi52"] = round(float(tail["high"].max()), 2)
        sig["lo52"] = round(float(tail["low"].min()), 2)
        vols = df["volume"].dropna()
        if len(vols) > 20 and float(vols.iloc[-21:-1].mean()) > 0:
            sig["vol_ratio"] = round(float(vols.iloc[-1]) /
                                     float(vols.iloc[-21:-1].mean()), 2)
        if market == "HK" and "mcap" in row and pd.notna(row["mcap"]):
            sig["mc"] = f"{row['mcap'] / 1e8:.0f}亿"
        out_signals.append(sig)
        series[t] = build_series(df)
        if fund:
            try:
                fund_blocks[t] = fundamentals.build_fund_block(fund, df)
            except Exception as e:  # noqa: BLE001
                log.debug("[%s] %s 财务块构建异常: %s", market, t, e)

    out_signals.sort(key=lambda s: (s["age"], -s["lift"]))
    # stats：历史表现（2026-12-17 总裁定）：信号点买入，观察窗
    # 60 个交易日内任一收盘涨过信号点记胜；加权评分按涨幅与
    # 速度计（score = 最大涨幅/(1+达到天数/10)，取事件均值）。
    # 只统计已满观察窗的事件，每事件进账、同股 10 日内去重。
    # 当前股票池回测，有幸存者偏差。
    stats = {
        "sr_rate": round(sr_win / sr_n, 4) if sr_n else None,
        "sr_n": sr_n,
        "sr_win": sr_win,
        "sr_score": round(sr_score_sum / sr_n, 4) if sr_n else None,
        "sr_gmax": round(sr_gmax_sum / sr_n, 4) if sr_n else None,
        "sr_tfirst": round(sr_tfirst_sum / sr_win, 1) if sr_win else None,
        "sr_horizon": signals.SR_HORIZON,
        "sr_from": sr_from,
        "sr_to": sr_to,
        "sr_sub": {k: {"n": v[0],
                       "score": round(v[1] / v[0], 4) if v[0] else None,
                       "rate": round(v[2] / v[0], 4) if v[0] else None}
                   for k, v in sr_sub.items()},
        # 近 12 个事件月评分走势（事件须满 60 日观察窗，最新月滞后）
        "sr_months": [{"m": m, "n": v[0],
                       "score": round(v[1] / v[0], 4)}
                      for m, v in sorted(sr_months.items())[-12:]],
    }
    block = {
        "label": MARKET_LABEL[market],
        "cutoff": cutoff,
        "universe": len(tickers),
        "scanned": len(data),
        "failed": len(failed),
        "stats": stats,
        "signals": out_signals,
        "series": series,
        "fund": fund_blocks,
    }
    if fund_on:
        block["fund_excluded"] = fund_excluded
    log.info("[%s] 信号 %d 只（周线确认 %d）", market, len(out_signals),
             sum(1 for s in out_signals if s["weekly"]))
    log.info("[%s] 历史表现(信号后%d日涨过信号点) 胜率 %s 加权评分 %s"
             "（%d/%d，%s~%s）",
             market, signals.SR_HORIZON,
             f"{stats['sr_rate'] * 100:.1f}%" if sr_n else "无样本",
             f"{stats['sr_score'] * 100:.2f}%" if sr_n else "-",
             sr_win, sr_n, sr_from, sr_to)
    return block


SECTOR_CN = {
    "Technology": "科技", "Healthcare": "医疗保健",
    "Financial Services": "金融", "Consumer Cyclical": "可选消费",
    "Consumer Defensive": "必需消费", "Industrials": "工业",
    "Energy": "能源", "Basic Materials": "原材料",
    "Real Estate": "房地产", "Utilities": "公用事业",
    "Communication Services": "通信服务",
}


def build_report(markets: dict) -> dict:
    """自动量化报告（分市场总览/板块/类型/个股亮点），随 data.js 下发。

    前端「研究」页渲染；headline 为一句话简报，挂在筛选页侧栏，
    每轮更新（8 小时）自动刷新。"""
    rep: dict = {"markets": {}, "headline": [],
                 "authors": {
                     "overview": {"name": "林晚晴", "title": "首席策略师",
                                  "org": "QS 研究部"},
                     "sectors": {"name": "陈默", "title": "板块分析师",
                                 "org": "QS 研究部"},
                     "types": {"name": "量化模型组", "title": "信号研究",
                               "org": "QS 量化实验室"},
                     "highlights": {"name": "苏青", "title": "个股研究员",
                                    "org": "QS 研究部"},
                     "months": {"name": "绩效评估组", "title": "评分跟踪",
                                "org": "QS 绩效评估中心"},
                 }}
    for m, label in (("US", "美股"), ("HK", "港股")):
        blk = markets.get(m)
        if not blk:
            continue
        sigs = blk.get("signals") or []
        n = len(sigs)
        age0 = sum(1 for x in sigs if x["age"] == 0)
        wk = sum(1 for x in sigs if x["weekly"])
        failed = sum(1 for x in sigs if x.get("failed"))
        obs = [x for x in sigs if x["age"] >= 1]
        win1 = sum(1 for x in obs if x.get("win1"))
        # 板块分布
        sec: dict[str, list] = {}
        for x in sigs:
            name = SECTOR_CN.get(x.get("sector") or "",
                                 x.get("sector") or "未分类")
            sec.setdefault(name, []).append(x)
        sectors = sorted(
            ({"sector": k, "n": len(v),
              "share": round(len(v) / n, 4) if n else 0,
              "avg_lift": round(sum(x["lift"] for x in v) / len(v), 1)}
             for k, v in sec.items()),
            key=lambda d: -d["n"])[:8]
        fund = blk.get("fund") or {}
        pe_rows = sorted(
            ({"ticker": x["ticker"], "name": x["name"],
              "pe_ttm": fund[x["ticker"]]["pe_ttm"], "age": x["age"]}
             for x in sigs
             if (fund.get(x["ticker"]) or {}).get("pe_ttm")),
            key=lambda d: d["pe_ttm"])[:5]
        rep["markets"][m] = {
            "label": label, "cutoff": blk.get("cutoff"),
            "signals": n, "age0": age0, "weekly": wk,
            "weekly_share": round(wk / n, 4) if n else 0,
            "failed_share": round(failed / n, 4) if n else 0,
            "win1_rate": round(win1 / len(obs), 4) if obs else None,
            "fund_excluded": blk.get("fund_excluded"),
            "sectors": sectors,
            "stats": blk.get("stats") or {},
            "top_lift": [{"ticker": x["ticker"], "name": x["name"],
                          "lift": x["lift"], "age": x["age"],
                          "weekly": x["weekly"]}
                         for x in sorted(sigs, key=lambda x: -x["lift"])[:5]],
            "top_gmax5": [{"ticker": x["ticker"], "name": x["name"],
                           "gmax5": x["gmax5"], "age": x["age"]}
                          for x in sorted(
                              (x for x in sigs if x.get("gmax5") is not None),
                              key=lambda x: -x["gmax5"])[:5]],
            "low_pe": pe_rows,
        }
        top_sec = sectors[0] if sectors else None
        line = (f"{label}信号 {n} 只，今日新增 {age0} 只，"
                f"周线确认占 {wk / n:.0%}" if n else f"{label}暂无信号")
        if top_sec and n:
            line += (f"，信号最集中于{top_sec['sector']}"
                     f"（{top_sec['n']} 只，占 {top_sec['share']:.0%}）")
        st = blk.get("stats") or {}
        if st.get("sr_score") is not None:
            line += f"；历史加权评分 {st['sr_score']:.2%}"
        rep["headline"].append(line + "。")
        # 虚拟编辑点评（数据驱动模板，随每轮更新刷新）
        mk = rep["markets"][m]
        st = mk["stats"]
        sub = st.get("sr_sub") or {}
        mk["commentary"] = {}
        if n:
            mk["commentary"]["overview"] = (
                f"{label}本轮共 {n} 只底背离信号，今日新增 {age0} 只，"
                f"周线确认 {wk} 只（{wk / n:.0%}）。"
                + (f"已观察信号中 {win1 / len(obs):.0%} 已在五日内涨过"
                   f"买入点 1%，" if obs else "")
                + f"已跌破信号低的占 {failed / n:.0%}，"
                  f"财务过滤另剔除了 {blk.get('fund_excluded') or 0} 只"
                  f"亏损股，剩下的信号质量相对干净。")
            if sectors:
                top3 = "、".join(f"{x['sector']} {x['n']} 只"
                                 for x in sectors[:3])
                mk["commentary"]["sectors"] = (
                    f"信号分布上，{top3} 居前。"
                    f"{sectors[0]['sector']}占全部信号 "
                    f"{sectors[0]['share']:.0%}，平均 RSI 抬升 "
                    f"{sectors[0]['avg_lift']} 点；板块越集中，"
                    f"越要留意是板块系统性超跌还是个股独立见底。")
            if sub.get("weekly") and sub.get("nowk"):
                w_sc, n_sc = sub["weekly"]["score"], sub["nowk"]["score"]
                verdict = ("周线确认在该市场确实筛得出好信号"
                           if (w_sc or 0) > (n_sc or 0)
                           else "周线确认在该市场并未带来更高评分，"
                                "筛选时不必把它当硬门槛")
                mk["commentary"]["types"] = (
                    f"历史子集评分：周线确认 {w_sc:.2%}，未确认 "
                    f"{n_sc:.2%}，{verdict}。RSI 抬升 5–10 点的信号"
                    f"评分 {sub['lift_mid']['score']:.2%}，"
                    f"小于 5 点的 {sub['lift_lo']['score']:.2%}，"
                    f"大于等于 10 点的 {sub['lift_hi']['score']:.2%}。")
            months = st.get("sr_months") or []
            if len(months) > 1:
                best = max(months, key=lambda x: x["score"])
                worst = min(months, key=lambda x: x["score"])
                mk["commentary"]["months"] = (
                    f"近 12 个事件月评分在 {worst['score']:.2%} 到 "
                    f"{best['score']:.2%} 之间波动，最好的是 "
                    f"{best['m']}，最差的是 {worst['m']}。"
                    f"最新事件月 {months[-1]['m']} 评分 "
                    f"{months[-1]['score']:.2%}，"
                    f"{'高于' if months[-1]['score'] > (st.get('sr_score') or 0) else '低于'}"
                    f"两年均值 {st.get('sr_score', 0):.2%}。")
            if mk["top_lift"]:
                t0 = mk["top_lift"][0]
                mk["commentary"]["highlights"] = (
                    f"本轮 RSI 抬升最强的是 {t0['ticker']}"
                    f"（{t0['name']}），抬升 {t0['lift']} 点，"
                    f"日龄 {t0['age']} 天"
                    f"{'，且有周线确认' if t0['weekly'] else ''}。"
                    f"低 PE 榜上信号股估值最低的几只已列在下方，"
                    f"便宜不等于见底，仍要看信号后五日表现。")
    return rep


# (分组, 页签, 代码, 名称)：页签供主页指数卡切换（美股/港股/亚股/欧股/商品汇率）
MACRO_TICKERS = [
    ("股指", "美股", "^GSPC", "标普500"), ("股指", "美股", "^IXIC", "纳斯达克"),
    ("股指", "美股", "^DJI", "道琼斯"),
    ("股指", "港股", "^HSI", "恒生指数"), ("股指", "港股", "^HSCE", "恒生国企"),
    ("股指", "亚股", "000001.SS", "上证指数"), ("股指", "亚股", "^N225", "日经225"),
    ("股指", "亚股", "^HSI", "恒生指数"),
    ("股指", "欧股", "^FTSE", "英国FTSE"), ("股指", "欧股", "^GDAXI", "德国DAX"),
    ("股指", "欧股", "^FCHI", "法国CAC"),
    ("商品", "商品汇率", "GC=F", "黄金"), ("商品", "商品汇率", "CL=F", "WTI原油"),
    ("商品", "商品汇率", "SI=F", "白银"), ("商品", "商品汇率", "HG=F", "铜"),
    ("汇率", "商品汇率", "DX-Y.NYB", "美元指数"),
    ("汇率", "商品汇率", "CNY=X", "美元/人民币"),
    ("汇率", "商品汇率", "JPY=X", "美元/日元"),
    ("汇率", "商品汇率", "EURUSD=X", "欧元/美元"),
    ("债券", "商品汇率", "^TNX", "美债10年收益率"),
    ("债券", "商品汇率", "^TYX", "美债30年收益率"),
    ("加密", "商品汇率", "BTC-USD", "比特币"),
    ("加密", "商品汇率", "ETH-USD", "以太坊"),
]


def fetch_macro() -> list[dict]:
    """行情页宏观仪表盘（TradingEconomics 式）：股指/商品/汇率/债券/加密。"""
    tickers = list(dict.fromkeys(t for _, _, t, _ in MACRO_TICKERS))
    try:
        data, _failed = quotes.yf_download(tickers, period="3mo", min_rows=10)
    except Exception as e:  # noqa: BLE001
        log.warning("宏观行情抓取失败: %s", e)
        return []
    out = []
    for group, tab, t, name in MACRO_TICKERS:
        df = data.get(t)
        if df is None or len(df) < 6:
            continue
        closes = df["close"].dropna()
        last = float(closes.iloc[-1])
        day = df.iloc[-1]
        out.append({
            "group": group, "tab": tab, "ticker": t, "name": name,
            "last": round(last, 4),
            "chg1": round(last / float(closes.iloc[-2]) - 1, 4),
            "chg_amt": round(last - float(closes.iloc[-2]), 4),
            "chg5": round(last / float(closes.iloc[-6]) - 1, 4),
            "open": round(float(day["open"]), 4),
            "high": round(float(day["high"]), 4),
            "low": round(float(day["low"]), 4),
            "prev_close": round(float(closes.iloc[-2]), 4),
            "spark": [round(float(v), 4) for v in closes.iloc[-30:]],
            "date": closes.index[-1].strftime("%Y-%m-%d"),
        })
    return out


def build_strategy(markets: dict, report: dict) -> dict:
    """策略页：虚拟 CIO 按信号广度/周线占比/评分给出姿态评级。"""
    out = {"author": {"name": "陆则明", "title": "首席投资官",
                      "org": "QS 策略部"}, "markets": {}}
    for m, label in (("US", "美股"), ("HK", "港股")):
        blk = markets.get(m)
        r = (report.get("markets") or {}).get(m)
        if not blk or not r:
            continue
        breadth = r["signals"] / max(blk.get("scanned") or 1, 1)
        score = (r["stats"].get("sr_score") or 0) * 100
        # 姿态分：广度高=超跌信号多（逆向加分），周线占比与评分加分，
        # 已跌破占比扣分。0-100，纯规则透明可复算。
        pts = (min(breadth / 0.25, 1) * 35 + r["weekly_share"] * 25
               + min(score / 4.5, 1) * 25 + (1 - r["failed_share"]) * 15)
        posture = ("积极" if pts >= 65 else "中性偏积极" if pts >= 55
                   else "中性" if pts >= 45 else "谨慎")
        out["markets"][m] = {
            "label": label, "points": round(pts, 1), "posture": posture,
            "breadth": round(breadth, 4),
            "commentary": (
                f"{label}信号广度 {breadth:.0%}（{r['signals']} 只 / "
                f"扫描 {blk.get('scanned')} 只），周线确认占比 "
                f"{r['weekly_share']:.0%}，历史加权评分 {score:.2f}%，"
                f"已跌破占比 {r['failed_share']:.0%}。综合姿态分 "
                f"{pts:.0f}，评级「{posture}」。广度高说明超跌面广，"
                f"逆向机会多，但也要等五日成功率确认反弹成色，"
                f"分批比一把梭更稳妥。"),
        }
    return out


def build_news(report: dict, macro: list[dict], generated_at: str) -> list[dict]:
    """资讯流：虚拟编辑部按本轮数据事件自动发稿。"""
    items = []
    for line in report.get("headline") or []:
        items.append({"desk": "QS 研究部 · 林晚晴", "title": "信号简报",
                      "cat": "焦点", "body": line})
    for m, r in (report.get("markets") or {}).items():
        if r.get("sectors"):
            top = r["sectors"][0]
            items.append({
                "desk": "QS 研究部 · 陈默", "cat": "板块",
                "title": f"{r['label']}板块观察",
                "body": f"{top['sector']}信号 {top['n']} 只居首，"
                        f"占全部 {top['share']:.0%}，平均 RSI 抬升 "
                        f"{top['avg_lift']} 点。"})
        if r.get("top_lift"):
            t0 = r["top_lift"][0]
            items.append({
                "desk": "QS 研究部 · 苏青", "cat": "信号",
                "title": f"{r['label']}个股雷达",
                "body": f"{t0['ticker']}（{t0['name']}）RSI 抬升 "
                        f"{t0['lift']} 点为本轮最强，日龄 {t0['age']} 天"
                        f"{'，周线同步确认' if t0['weekly'] else ''}。"})
    movers = sorted((x for x in macro if abs(x["chg1"]) >= 0.01),
                    key=lambda x: -abs(x["chg1"]))[:4]
    for x in movers:
        items.append({
            "desk": "QS 宏观组 · 顾衡", "cat": "国际财经",
            "title": f"{x['name']}异动",
            "body": f"{x['name']}最新 {x['last']}，单日 "
                    f"{x['chg1']:+.2%}，五日 {x['chg5']:+.2%}（{x['date']}）。"})
    for it in items:
        it["time"] = generated_at
    return items


def load_existing_markets() -> dict:
    """读取既有 data.js 中的各市场数据块（用于跨次运行合并）。"""
    if not DATA_JS.exists():
        return {}
    try:
        text = DATA_JS.read_text(encoding="utf-8")
        payload = text.split("=", 1)[1].strip().rstrip(";")
        old = json.loads(payload)
        return old.get("markets") or {}
    except Exception:  # noqa: BLE001
        return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", choices=["us", "hk", "all"], default="all")
    args = ap.parse_args()
    markets = ["US", "HK"] if args.market == "all" else [args.market.upper()]

    rpt = {"markets": load_existing_markets()}
    updated = False
    for m in markets:
        try:
            block = run_market(m)
        except Exception as e:  # noqa: BLE001
            log.error("[%s] 市场更新失败: %s（保留该市场旧数据）", m, e)
            block = None
        if block is not None:
            rpt["markets"][m] = block
            updated = True
    if not updated:
        log.error("所有市场均未更新，保留旧 data.js")
        return 1

    rpt["generated_at"] = datetime.now(timezone.utc).strftime(
        "%Y-%m-%d %H:%M UTC")
    rpt["report"] = build_report(rpt["markets"])
    rpt["report"]["generated_at"] = rpt["generated_at"]
    rpt["macro"] = fetch_macro()
    rpt["strategy"] = build_strategy(rpt["markets"], rpt["report"])
    rpt["news"] = build_news(rpt["report"], rpt["macro"],
                             rpt["generated_at"])
    DATA_JS.parent.mkdir(exist_ok=True)
    payload = json.dumps(rpt, ensure_ascii=False, separators=(",", ":"))
    DATA_JS.write_text(f"window.RPT_DATA={payload};\n", encoding="utf-8")
    log.info("data.js 已写入 %.1f KB", DATA_JS.stat().st_size / 1024)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    sys.exit(main())
