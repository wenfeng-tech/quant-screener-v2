"""RSI(14) 底背离信号检测（与原项目口径一致，见 README「方法学」）。

统一以**收盘价**判定低点（与原项目一致：分形、新低均按收盘）：
- RSI(14) Wilder 平滑，基于复权收盘价。
- 摆动低点（前低 d1）：±5 根 K 线分形确认的低点（收盘价最低）。
- 信号日 d2：收盘创新低（close[d2] < close[d1]）且 RSI 未创新低
  （rsi[d2] >= rsi[d1]，允许持平），d2 与 d1 间隔 >= 5 个交易日，
  d1 在 60 个交易日内；d2 收盘价为其前 5 日内最低。
- 失败信号保留：d2 之后收盘跌破 d2 收盘的信号照样上报，标
  failed=True 并记 fail_date（首次跌破日）；未跌破 failed=False、
  fail_date 为空字符串。此前版本要求 d2 之后未跌破（回采有效），
  跌破的信号直接不进 data.js，等于剔除失败信号、成功率虚高，
  故改为保留并标记。前端各日龄桶显示的「未跌破率」= 该桶
  未跌破数 / 总数，只是截至今日的快照：日龄 0 必然 100%、各桶
  观察期不同不可比，且每股只留最近信号、旧失败会被新信号顶掉，
  不能当成功率用。
- 日龄 = d2 距最后一个交易日的交易日数（0-5 天）。
- 每只股票只保留最近一个信号（失败的也算，见 detect_daily）。

历史成功率（固定期限回测，见 historical_events）：
- 在约 2 年日线上扫描全部底背离事件，事件定义与实时信号一致
  （分形前低、收盘新低 + RSI 未创新低、间隔 5-60 日、左侧 5 日
  最低、RSI <= 45），不要求右侧未跌破——跌不跌破是结果。
- 同一只股票事件间隔至少 10 个交易日（10 日内一簇只记第一个
  事件日），避免同一底部连报多日灌水样本。
- 结果按固定期限判：信号后 5 个交易日内任一收盘跌破信号低记
  失败，5 日全程未跌破记成功；只统计已满 5 个后续交易日的
  事件，未满的不进分母。每个事件都进账，不被后来的信号顶掉。
- 这是当前股票池的回测：已退市/调出股票池的股票历史信号不在
  样本内，存在幸存者偏差，界面与 README 均须标注「回测」。

周线确认（口径不变）：
- 周线 RSI(14)，±3 周分形前低 w1（收盘价判定）；
- 近 8 周内存在周低点 w2：周收盘新低（close[w2] < close[w1]）
  且周 RSI 未创新低，w2 之后周收盘未跌破。
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger("signals")

RSI_N = 14
FRACTAL_K = 5          # 日线分形 ±5
WK_FRACTAL_K = 3       # 周线分形 ±3
MIN_GAP = 5            # d2 与 d1 最小间隔（交易日）
MAX_LOOKBACK = 60      # d1 距 d2 最大间隔
MAX_AGE = 5            # 信号最大日龄
RSI_MAX_DAILY = 45.0   # 日线 RSI 上限（背离发生在偏弱区）
RSI_MAX_WEEKLY = 55.0  # 周线 RSI 上限
WK_LOOKBACK = 8        # 周线新低窗口（周）
LIFT_EPS = 0.051       # 「RSI 未创新低」容忍度（吸收四舍五入持平）
SR_HORIZON = 60        # 历史表现观察窗（信号后交易日数，任意天数涨过信号点）
SR_MIN_SEP = 10        # 同股历史事件最小间隔（交易日，簇去重）


def wilder_rsi(close: pd.Series, n: int = RSI_N) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0)
    dn = (-delta).clip(lower=0.0)
    au = up.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    ad = dn.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = au / ad.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = rsi.mask(ad.eq(0) & au.gt(0), 100.0)   # 只涨不跌
    rsi = rsi.mask(ad.eq(0) & au.eq(0), 50.0)    # 横盘
    return rsi


def _confirmed_swing_lows(px: np.ndarray, k: int) -> np.ndarray:
    """±k 分形确认的摆动低点（收盘价最低，允许并列）。"""
    n = len(px)
    out = np.zeros(n, dtype=bool)
    for i in range(k, n - k):
        w = px[i - k:i + k + 1]
        if px[i] == w.min() and (w < px[i]).sum() == 0:
            out[i] = True
    return out


def _provisional_low(i: int, close: np.ndarray, k: int) -> bool:
    """「当前低点」：收盘价为左侧 k 根内最低，且之后收盘未跌破。

    周线确认仍用这个口径（w2 之后周收盘未跌破才算确认）。
    日线信号改用 _left_low + failed 标记，见 detect_daily。
    """
    left = close[max(0, i - k):i]
    if len(left) and close[i] >= left.min():
        return False
    right = close[i + 1:]
    if len(right) and close[i] > right.min():
        return False
    return True


def _left_low(i: int, close: np.ndarray, k: int) -> bool:
    """信号低点左侧条件：收盘价为左侧 k 根内最低（严格新低）。

    与 _provisional_low 的区别是不看右侧：日线信号即使之后收盘
    跌破信号低也照样上报（标 failed），不再直接剔除。
    """
    left = close[max(0, i - k):i]
    return not (len(left) and close[i] >= left.min())


def _find_pair(close, rsi, swings, i2, max_rsi, min_gap, max_lookback):
    """给定信号低点 i2，找最近的有效前低 i1；返回 i1 或 None。

    三低修正（2026-12-17 总裁定）：一点前低、二点跌破一点成信号
    并反弹后，三点低于一点但高于二点，不再算信号——i1 与 i2 之间
    只要出现过低于 i2 的收盘，i2 就不是相对前低结构的新低，
    配对作废（更早的前低同理，不再往前找）。"""
    if not (0 < rsi[i2] <= max_rsi):
        return None
    lo = max(0, i2 - max_lookback)
    for i1 in range(i2 - min_gap, lo - 1, -1):
        if not swings[i1]:
            continue
        if not (0 < rsi[i1] <= max_rsi):
            continue
        if close[i2] < close[i1] and rsi[i2] >= rsi[i1] - LIFT_EPS:
            if close[i1 + 1:i2].min() < close[i2]:
                return None
            return i1
    return None


def detect_daily(df: pd.DataFrame) -> dict | None:
    """日线底背离。返回信号 dict 或 None。

    每只股票只保留最近一个信号：按日龄从小到大（信号日从新到旧）
    找第一个能与前低配对的信号低点即返回。连续新低时最新低点
    先被选中，旧低点不再单独上报，不会一只股票报多个信号；
    若最新低点本身配不上对（例如急跌使 RSI 同步创新低），
    则继续往前找，更早的信号照样上报并按是否跌破标 failed。
    """
    close = df["close"].to_numpy(float)
    rsi = wilder_rsi(df["close"]).to_numpy(float)
    n = len(df)
    if n < MAX_LOOKBACK + 10:
        return None
    swings = _confirmed_swing_lows(close, FRACTAL_K)
    dates = df.index
    for age in range(0, MAX_AGE + 1):
        i2 = n - 1 - age
        if i2 < MAX_LOOKBACK // 2:
            break
        if not _left_low(i2, close, FRACTAL_K):
            continue
        i1 = _find_pair(close, rsi, swings, i2,
                        RSI_MAX_DAILY, MIN_GAP, MAX_LOOKBACK)
        if i1 is None:
            continue
        # 失败判定：信号日之后任一收盘严格跌破信号低即失败，
        # fail_date 记首次跌破日（与旧版回采判定同一口径：
        # 旧版 close[i2] > right.min() 才剔除，等价于此处严格跌破）。
        right = close[i2 + 1:]
        broke = np.nonzero(right < close[i2])[0]
        failed = len(broke) > 0
        # 五日桶成功口径（2026-12-17 总裁定）：信号后 5 个交易日内
        # 任一收盘高于买入点（信号日收盘）1% 即成功；日龄不足 5 天
        # 按已观察天数判，日龄 0 尚无观察日 win1=False 前端显示 —。
        fut5 = close[i2 + 1:i2 + 6]
        win1 = bool(len(fut5) and fut5.max() > close[i2] * 1.01)
        gmax5 = round(float(fut5.max() / close[i2] - 1) * 100, 1) \
            if len(fut5) else None
        last_close = close[-1]
        return {
            "d1": dates[i1].strftime("%Y-%m-%d"),
            "c1": round(float(close[i1]), 4),
            "r1": round(float(rsi[i1]), 1),
            "d2": dates[i2].strftime("%Y-%m-%d"),
            "c2": round(float(close[i2]), 4),
            "r2": round(float(rsi[i2]), 1),
            "lift": round(float(rsi[i2] - rsi[i1]), 1),
            "age": int(age),
            "post": round((last_close / close[i2] - 1) * 100, 1),
            "last": round(float(last_close), 4),
            "failed": bool(failed),
            "win1": win1,
            "gmax5": gmax5,
            "fail_date": (dates[i2 + 1 + broke[0]].strftime("%Y-%m-%d")
                          if failed else ""),
        }
    return None


def _rsi_np(close: np.ndarray, n: int = RSI_N) -> np.ndarray:
    """Wilder RSI 的 numpy 版（与 wilder_rsi 同口径，供周线 as-of 用）。"""
    delta = np.diff(close, prepend=close[0])
    up = np.clip(delta, 0, None)
    dn = np.clip(-delta, 0, None)
    au = np.zeros(len(close)); ad = np.zeros(len(close))
    alpha = 1 / n
    for i in range(1, len(close)):
        au[i] = au[i - 1] + alpha * (up[i] - au[i - 1])
        ad[i] = ad[i - 1] + alpha * (dn[i] - ad[i - 1])
    out = np.full(len(close), np.nan)
    ok = np.arange(len(close)) >= n
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = np.where(ad > 0, au / np.where(ad > 0, ad, 1), np.nan)
        out = np.where(ok, 100 - 100 / (1 + rs), np.nan)
    out = np.where(ok & (ad == 0) & (au > 0), 100.0, out)
    out = np.where(ok & (ad == 0) & (au == 0), 50.0, out)
    return out


def _weekly_confirm_asof(wk_close: np.ndarray, wk_labels, date, cur_close):
    """事件日当时的周线确认：只用事件日之前（含当周至今）的周线。

    wk_close/wk_labels 为全程周收盘（W-FRI）与周标签；当周未走完，
    以事件日收盘作为当周周收盘。判定与 weekly_confirm 一致：
    近 8 周内周收盘新低 + 周 RSI 未创新低且之后未跌破。"""
    # 当周标签 = 事件日所在周的周五
    friday = date + pd.Timedelta(days=(4 - date.weekday()) % 7)
    pos = int(np.searchsorted(wk_labels.values,
                              np.datetime64(friday.normalize())))
    closes = np.concatenate([wk_close[:pos], [cur_close]])
    if len(closes) < 30:
        return False
    rsi = _rsi_np(closes)
    swings = _confirmed_swing_lows(closes, WK_FRACTAL_K)
    n = len(closes)
    for back in range(0, WK_LOOKBACK + 1):
        w2 = n - 1 - back
        if w2 < 15:
            break
        if not _provisional_low(w2, closes, WK_FRACTAL_K):
            continue
        if _find_pair(closes, rsi, swings, w2,
                      RSI_MAX_WEEKLY, WK_FRACTAL_K, 30) is not None:
            return True
    return False


def historical_events(df: pd.DataFrame,
                      horizon: int = SR_HORIZON,
                      min_sep: int = SR_MIN_SEP) -> list[dict]:
    """扫描一只股票全部历史底背离事件，判固定期限成败。

    事件定义与实时信号一致（见模块 docstring）：分形前低 d1、
    信号日 d2 收盘新低且 RSI 未创新低、间隔 5-60 个交易日、
    d2 为左侧 5 日最低、两侧 RSI <= 45。不要求右侧未跌破。

    去重：事件按时间先后取，同一只股票相邻事件间隔至少
    min_sep 个交易日；min_sep 日内连出的信号视为同一簇，只记
    第一个事件日（其后 min_sep 日内的候选全部跳过）。

    结果按信号点买入评价：观察窗 horizon 个交易日内任一收盘
    涨过信号点记胜；评分 score = 最大涨幅/(1+达到天数/10)。
    只返回已满 horizon 个后续交易日的事件，未满的不进分母。
    每事件另带 lift（RSI 抬升）与 weekly（事件日当时周线确认），
    供子集评分对比。这是当前股票池回测（幸存者偏差见模块说明）。
    """
    close = df["close"].to_numpy(float)
    rsi = wilder_rsi(df["close"]).to_numpy(float)
    n = len(df)
    if n < MAX_LOOKBACK + horizon + 10:
        return []
    swings = _confirmed_swing_lows(close, FRACTAL_K)
    dates = df.index
    wk = df["close"].resample("W-FRI").last().dropna()
    wk_close = wk.to_numpy(float)
    wk_labels = wk.index
    events: list[dict] = []
    next_ok = 0                    # 下一事件允许的最早下标（去重）
    # i2 上限 n-1-horizon：保证信号后有满 horizon 个交易日
    for i2 in range(MAX_LOOKBACK // 2, n - horizon):
        if i2 < next_ok:
            continue
        if not _left_low(i2, close, FRACTAL_K):
            continue
        i1 = _find_pair(close, rsi, swings, i2,
                        RSI_MAX_DAILY, MIN_GAP, MAX_LOOKBACK)
        if i1 is None:
            continue
        fut = close[i2 + 1:i2 + 1 + horizon]
        gmax = float(fut.max() / close[i2] - 1)
        tmax = int(fut.argmax()) + 1
        above = np.nonzero(fut > close[i2])[0]
        events.append({
            "d2": dates[i2].strftime("%Y-%m-%d"),
            # 任意天数涨过信号点即胜；评分按涨幅与速度加权：
            # score = 最大涨幅 / (1 + 达到最大涨幅天数/10)
            "win": bool(len(above)),
            "gmax": gmax,
            "tmax": tmax,
            "tfirst": int(above[0]) + 1 if len(above) else None,
            "score": gmax / (1 + tmax / 10),
            "lift": float(rsi[i2] - rsi[i1]),
            "weekly": _weekly_confirm_asof(
                wk_close, wk_labels, dates[i2], float(close[i2])),
        })
        next_ok = i2 + min_sep
    return events


def weekly_confirm(df: pd.DataFrame) -> tuple[bool, str | None]:
    """周线底背离确认。返回 (是否确认, 周线低点周日)。"""
    wk = df.resample("W-FRI").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum",
    }).dropna(subset=["close"])
    if len(wk) < 30:
        return False, None
    close = wk["close"].to_numpy(float)
    rsi = wilder_rsi(wk["close"]).to_numpy(float)
    n = len(wk)
    swings = _confirmed_swing_lows(close, WK_FRACTAL_K)
    for back in range(0, WK_LOOKBACK + 1):
        w2 = n - 1 - back
        if w2 < 15:
            break
        if not _provisional_low(w2, close, WK_FRACTAL_K):
            continue
        w1 = _find_pair(close, rsi, swings, w2,
                        RSI_MAX_WEEKLY, WK_FRACTAL_K, 30)
        if w1 is not None:
            return True, wk.index[w2].strftime("%Y-%m-%d")
    return False, None


def detect_stock(df: pd.DataFrame) -> dict | None:
    sig = detect_daily(df)
    if sig is None:
        return None
    wk_ok, wk_date = weekly_confirm(df)
    sig["weekly"] = bool(wk_ok)
    sig["weekly_low"] = wk_date or ""
    return sig
