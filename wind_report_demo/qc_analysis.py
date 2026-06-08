from __future__ import annotations

import numpy as np
import pandas as pd

# 依据 GB/T 18710-2002、NB/T 31147-2018 及示例可研中的合理性条款（简化实现）


def _layer_cols(wide: pd.DataFrame, name: str) -> list[str]:
    out = []
    for c in wide.columns:
        if c.startswith(f"{name}_") and c.endswith("m"):
            out.append((int(c[len(name) + 1 : -1]), c))
    return [c for _, c in sorted(out)]


def qc_flags(wide: pd.DataFrame) -> dict:
    """返回各高度不合理条数统计（逐层逐时刻）。"""
    summary = {}
    total_rows = len(wide)
    for c in _layer_cols(wide, "speed"):
        h = int(c.replace("speed_", "").replace("m", ""))
        sp = wide[f"speed_{h}m"]
        dcol = f"direction_{h}m"
        bad_speed = (sp < 0) | (sp > 40) | sp.isna()
        bad = bad_speed
        if dcol in wide.columns:
            dr = wide[dcol]
            bad_dir = (dr < 0) | (dr > 360) | dr.isna()
            bad = bad_speed | bad_dir
        summary[h] = {"invalid_speed_dir": int(bad.sum()), "rows": total_rows}
    return {"per_height": summary, "total_timestamps": total_rows}


def consecutive_unchanged_hours(wide: pd.DataFrame, height: int, wind_gt: float = 5.0, n_hours: int = 6) -> int:
    """(3) 简化：风速>wind_gt 且连续 n_hours 小时风速与风向完全不变（按整点聚合后检查）。"""
    col_s, col_d = f"speed_{height}m", f"direction_{height}m"
    if col_s not in wide.columns or col_d not in wide.columns:
        return 0
    g = wide.set_index("data_time").resample("h").mean(numeric_only=True)
    if col_s not in g.columns:
        return 0
    mask = g[col_s] > wind_gt
    bad_segments = 0
    i = 0
    while i < len(g):
        if not mask.iloc[i]:
            i += 1
            continue
        j = i
        while j < len(g) and mask.iloc[j] and g[col_s].iloc[j] == g[col_s].iloc[i] and g[col_d].iloc[j] == g[col_d].iloc[i]:
            j += 1
        seg_len = j - i
        if seg_len >= n_hours:
            bad_segments += seg_len - n_hours + 1
        i = j
    return bad_segments


def hourly_delta_violations(wide: pd.DataFrame, max_delta: float = 6.0) -> int:
    """(4) 相邻小时平均风速变化 > max_delta 的次数（各高度最大）。"""
    viol = 0
    for c in _layer_cols(wide, "speed"):
        hmean = wide.set_index("data_time")[c].resample("h").mean()
        dv = hmean.diff().abs()
        viol += int((dv > max_delta).sum())
    return viol


def completeness_by_height(long: pd.DataFrame, tmin, tmax) -> pd.DataFrame:
    """期望 15min 网格上每层一行。"""
    long = long[(long["data_time"] >= tmin) & (long["data_time"] <= tmax)]
    layers = sorted(long["layer"].dropna().unique())
    idx = pd.date_range(tmin, tmax, freq="15min")
    rows = []
    for h in layers:
        sub = long[long["layer"] == h].set_index("data_time").reindex(idx)
        n = len(idx)
        miss = int(sub["speed"].isna().sum())
        rows.append({"height_m": int(h), "expected": n, "missing": miss, "complete_rate_pct": round(100 * (1 - miss / n), 3)})
    return pd.DataFrame(rows)


def drop_invalid(wide: pd.DataFrame) -> pd.DataFrame:
    out = wide.copy()
    for c in _layer_cols(out, "speed"):
        h = int(c.replace("speed_", "").replace("m", ""))
        dcol = f"direction_{h}m"
        bad = (out[c] < 0) | (out[c] > 40) | out[c].isna()
        if dcol in out.columns:
            bad |= (out[dcol] < 0) | (out[dcol] > 360) | out[dcol].isna()
            out.loc[bad, [c, dcol]] = np.nan
        else:
            out.loc[bad, [c]] = np.nan
    return out
