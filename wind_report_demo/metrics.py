from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def pressure_to_pa(p_kpa: float) -> float:
    """Excel 中气压约为 90~94，判定为 kPa，换算为 Pa。"""
    return float(p_kpa) * 1000.0


def air_density_kg_m3(pressure_kpa: pd.Series, temp_c: pd.Series) -> pd.Series:
    p_pa = pressure_kpa.astype(float) * 1000.0
    t_k = temp_c.astype(float) + 273.15
    r = 287.05
    return p_pa / (r * t_k)


def mean_power_density_w_m2(speed: pd.Series, rho: pd.Series) -> float:
    """按时段平均风功率密度 G = mean(0.5 * rho * v^3)。"""
    v = speed.astype(float)
    r = rho.astype(float)
    g = 0.5 * r * (v**3)
    return float(g.mean())


def turbulence_hourly(wide: pd.DataFrame, height: int) -> tuple[float, float]:
    """
    以 1h 内 15min 序列的标准差/平均值作为湍流强度近似（Demo）。
    返回：全时段平均 TI，以及小时平均风速落在 14.5~15.5 m/s 时段的 TI 平均。
    """
    col = f"speed_{height}m"
    if col not in wide.columns:
        return float("nan"), float("nan")
    df = wide[["data_time", col]].dropna()
    df = df.set_index("data_time")
    ti_list = []
    ti_at_15 = []
    for _, g in df.groupby(pd.Grouper(freq="h")):
        if len(g) < 2:
            continue
        mu = g[col].mean()
        if mu <= 0:
            continue
        ti = g[col].std(ddof=1) / mu
        if np.isfinite(ti):
            ti_list.append(ti)
            if 14.5 <= mu <= 15.5:
                ti_at_15.append(ti)
    mean_ti = float(np.mean(ti_list)) if ti_list else float("nan")
    ti15 = float(np.mean(ti_at_15)) if ti_at_15 else float("nan")
    return mean_ti, ti15


def shear_exponents(wide: pd.DataFrame, heights: list[int]) -> dict[str, float]:
    """用年平均风速按幂律计算层间切变指数。"""
    means = {}
    for h in heights:
        c = f"speed_{h}m"
        if c in wide.columns:
            means[h] = float(wide[c].mean(skipna=True))
    out = {}
    hs = sorted(means)
    for i in range(len(hs) - 1):
        h1, h2 = hs[i], hs[i + 1]
        v1, v2 = means[h1], means[h2]
        if v1 > 0 and v2 > 0 and h2 > h1:
            alpha = np.log(v2 / v1) / np.log(h2 / h1)
            out[f"{h2}m_vs_{h1}m"] = float(alpha)
    return out


def weibull_fit(speed: pd.Series) -> tuple[float, float]:
    v = speed.dropna().values
    v = v[v > 0]
    if len(v) < 50:
        return float("nan"), float("nan")
    shape, loc, scale = stats.weibull_min.fit(v, floc=0)
    return float(shape), float(scale)


def monthly_mean_speed_power(wide: pd.DataFrame, heights: list[int]) -> pd.DataFrame:
    wide = wide.copy()
    wide["month"] = wide["data_time"].dt.month
    rows = []
    rho = wide["_rho"] if "_rho" in wide.columns else air_density_kg_m3(wide["pressure_kpa"], wide["temperature_10"])
    wide["_rho"] = rho
    for m in range(1, 13):
        sub = wide[wide["month"] == m]
        if sub.empty:
            continue
        row = {"month": m}
        for h in heights:
            c = f"speed_{h}m"
            if c not in sub.columns:
                continue
            row[f"v{h}"] = float(sub[c].mean(skipna=True))
            g = 0.5 * sub["_rho"] * (sub[c].astype(float) ** 3)
            row[f"g{h}"] = float(g.mean())
        rows.append(row)
    return pd.DataFrame(rows)


def diurnal_mean_speed_power(wide: pd.DataFrame, heights: list[int]) -> pd.DataFrame:
    wide = wide.copy()
    wide["hour"] = wide["data_time"].dt.hour
    rho = wide["_rho"] if "_rho" in wide.columns else air_density_kg_m3(wide["pressure_kpa"], wide["temperature_10"])
    wide["_rho"] = rho
    rows = []
    for hr in range(24):
        sub = wide[wide["hour"] == hr]
        row = {"hour": hr}
        for h in heights:
            c = f"speed_{h}m"
            if c not in sub.columns:
                continue
            row[f"v{h}"] = float(sub[c].mean(skipna=True))
            g = 0.5 * sub["_rho"] * (sub[c].astype(float) ** 3)
            row[f"g{h}"] = float(g.mean())
        rows.append(row)
    return pd.DataFrame(rows)


def speed_bin_distribution(speed: pd.Series, bins: int = 30) -> pd.DataFrame:
    """1 m/s 区间中心 i 表示区间 [i-0.5, i+0.5) m/s 的风速频率与风能频率（百分比）。"""
    v = speed.dropna()
    v = v[(v >= 0) & (v <= 40)]
    total = len(v)
    if total == 0:
        return pd.DataFrame()
    edges = np.arange(0.5, 30.5 + 1, 1.0)
    hist, _ = np.histogram(v, bins=edges)
    centers = np.arange(1, bins + 1)
    freq_pct = 100.0 * hist / total
    e_tot = float(np.sum(v**3))
    e_bins = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (v >= lo) & (v < hi)
        e_bins.append(float((v[m] ** 3).sum()))
    e_pct = 100.0 * np.array(e_bins) / (e_tot + 1e-12)
    return pd.DataFrame({"bin_ms": centers, "speed_freq_pct": freq_pct, "energy_freq_pct": e_pct})


def effective_hours_3_25(speed: pd.Series, dt_hours: float = 0.25) -> tuple[float, float, float]:
    """有效风速 3~25 m/s 时段小时数及风速/风能占比（按采样点近似）。"""
    v = speed.dropna()
    n = len(v)
    if n == 0:
        return 0.0, 0.0, 0.0
    m = (v >= 3) & (v <= 25)
    hours = float(m.sum() * dt_hours)
    spd_pct = 100.0 * m.sum() / n
    e_all = (v**3).sum()
    e_eff = ((v[m]) ** 3).sum()
    en_pct = 100.0 * e_eff / e_all if e_all > 0 else 0.0
    return hours, spd_pct, en_pct


def wind_rose_stats(direction: pd.Series, speed: pd.Series, n_sectors: int = 16) -> pd.DataFrame:
    """每扇区风向频率与风能频率（风能用 v^3 加权）。"""
    df = pd.DataFrame({"d": direction, "s": speed}).dropna()
    if df.empty:
        return pd.DataFrame()
    d = (df["d"].to_numpy() % 360.0).astype(float)
    s = df["s"].to_numpy().astype(float)
    bin_edges = np.linspace(-11.25, 360.0 - 11.25, n_sectors + 1)
    sector_idx = np.digitize(d, bin_edges) - 1
    sector_idx = np.clip(sector_idx, 0, n_sectors - 1)
    labels = [(bin_edges[i] + bin_edges[i + 1]) / 2 for i in range(n_sectors)]
    freq = np.bincount(sector_idx, minlength=n_sectors) / len(d) * 100.0
    w = s**3
    e_w = np.bincount(sector_idx, weights=w, minlength=n_sectors)
    e_pct = e_w / (e_w.sum() + 1e-12) * 100.0
    labs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return pd.DataFrame({"sector": labs, "dir_deg": labels, "freq_pct": freq, "energy_pct": e_pct})


def sector_label(deg: float) -> str:
    labs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    i = int(round(deg / 22.5)) % 16
    return labs[i]


def speed_bin_wide_table(wide: pd.DataFrame, heights: list[int], max_bin: int = 30) -> pd.DataFrame:
    """多高度风速/风能频率表（风速区间 1～max_bin m/s，与示例可研表 2.6-6 口径一致）。"""
    base = None
    for h in heights:
        c = f"speed_{h}m"
        if c not in wide.columns:
            continue
        b = speed_bin_distribution(wide[c], bins=30).rename(
            columns={
                "speed_freq_pct": f"{h}m_风速频率_pct",
                "energy_freq_pct": f"{h}m_风能频率_pct",
            }
        )
        if base is None:
            base = b.copy()
        else:
            base = base.merge(
                b[["bin_ms", f"{h}m_风速频率_pct", f"{h}m_风能频率_pct"]],
                on="bin_ms",
                how="outer",
            )
    if base is None:
        return pd.DataFrame()
    return base[base["bin_ms"] <= max_bin].reset_index(drop=True)
