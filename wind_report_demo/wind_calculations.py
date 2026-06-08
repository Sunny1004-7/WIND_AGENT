"""
风资源指标计算（与 GB/T 18710、NB/T 31147 及示例可研表述对齐）。
说明：本工程测风数据为 15 min 平均；规范中湍流强度以 10 min 为时段定义，
在仅有 15 min 序列时，采用「逐小时 4 个 15 min 样本」估计小时湍流强度并全年取平均，
作为对规范 10 min 湍流强度的工程近似（正文须如实说明）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

R_D = 287.05  # J/(kg·K)，干空气气体常数


def air_density_ideal_gas_kg_m3(pressure_kpa: np.ndarray | pd.Series, temp_c: np.ndarray | pd.Series) -> np.ndarray:
    """ρ = P / (R T)，P 取 Pa = 气压(kPa)×1000，T 为热力学温度(K)。"""
    p_pa = np.asarray(pressure_kpa, dtype=float) * 1000.0
    t_k = np.asarray(temp_c, dtype=float) + 273.15
    return p_pa / (R_D * t_k)


def saturation_vapor_pressure_hpa(temp_c: float) -> float:
    """Magnus 型近似，e_s 单位 hPa（与气象常用式一致）。"""
    t = float(temp_c)
    return 6.112 * np.exp((17.67 * t) / (t + 243.5))


def air_density_with_humidity_kg_m3(pressure_kpa: pd.Series, temp_c: pd.Series, rh_pct: pd.Series) -> pd.Series:
    """
    湿空气密度（工程常用近似）：ρ ≈ (P − 0.378e) / (R T)，
    e 由相对湿度与饱和水汽压估算；P 由 kPa→Pa。
    若 RH 缺测或为 0，退化为干空气 ρ = P/(RT)。
    """
    p_pa = pressure_kpa.astype(float) * 1000.0
    t_c = temp_c.astype(float).to_numpy()
    t_k = t_c + 273.15
    rh = rh_pct.astype(float).to_numpy()
    rho_dry = p_pa.to_numpy() / (R_D * t_k)
    es = 6.112 * np.exp((17.67 * t_c) / (t_c + 243.5))
    es = np.where(np.isfinite(t_c), es, np.nan)
    e_hpa = (rh / 100.0) * es
    e_hpa = np.clip(np.where(np.isfinite(e_hpa), e_hpa, 0.0), 0, None)
    e_pa = e_hpa * 100.0
    use_vapor = np.isfinite(rh) & (rh > 0) & np.isfinite(es)
    rho = rho_dry.copy()
    rho[use_vapor] = ((p_pa.to_numpy() - 0.378 * e_pa) / (R_D * t_k))[use_vapor]
    return pd.Series(rho, index=pressure_kpa.index)


def mean_wind_power_density_w_m2(v_ms: pd.Series, rho_kg_m3: pd.Series) -> float:
    """G = (1/N) Σ 0.5 ρ_i v_i^3（与示例可研中风功率密度统计口径一致）。"""
    v = v_ms.astype(float)
    r = rho_kg_m3.astype(float)
    m = v.notna() & r.notna()
    if not m.any():
        return float("nan")
    return float((0.5 * r[m] * (v[m] ** 3)).mean())


def _hourly_ti_series(wide: pd.DataFrame, height: int) -> pd.Series:
    """逐小时湍流强度 I = σ_h / V̄_h，σ_h 为本小时内 15 min 风速样本标准差（ddof=1）。"""
    col = f"speed_{height}m"
    if col not in wide.columns:
        return pd.Series(dtype=float)
    df = wide[["data_time", col]].dropna()
    g = df.groupby(df["data_time"].dt.floor("h"))[col]
    def _ti(x: pd.Series) -> float:
        if len(x) < 2:
            return np.nan
        mu = float(x.mean())
        if mu <= 0:
            return np.nan
        return float(x.std(ddof=1) / mu)

    return g.apply(_ti)


def turbulence_mean_and_at_v15(wide: pd.DataFrame, height: int) -> tuple[float, float]:
    """全年小时 TI 平均；V=15 m/s 行：小时平均风速 ∈ [14.5,15.5] 的小时 TI 再取平均。"""
    ti_h = _hourly_ti_series(wide, height)
    ti_h = ti_h[np.isfinite(ti_h)]
    mean_ti = float(ti_h.mean()) if len(ti_h) else float("nan")
    col = f"speed_{height}m"
    df = wide[["data_time", col]].dropna()
    vh = df.groupby(df["data_time"].dt.floor("h"))[col].mean()
    mask = (vh >= 14.5) & (vh <= 15.5)
    sub = ti_h.reindex(vh.index).loc[mask].dropna()
    ti15 = float(sub.mean()) if len(sub) else float("nan")
    return mean_ti, ti15


def circular_mean_deg(deg: pd.Series) -> float:
    """度 → 圆周平均（度）。"""
    x = np.deg2rad(deg.dropna().astype(float))
    if len(x) == 0:
        return float("nan")
    ang = float(np.rad2deg(np.arctan2(np.mean(np.sin(x)), np.mean(np.cos(x)))))
    return ang % 360.0


def turbulence_dominant_sector(wide: pd.DataFrame, height: int, sector_center_deg: float) -> float:
    """主导风向上：小时平均风向落入该扇区中心 ±11.25° 的小时 TI 平均。"""
    col_s, col_d = f"speed_{height}m", f"direction_{height}m"
    if col_s not in wide.columns or col_d not in wide.columns:
        return float("nan")
    df = wide[["data_time", col_s, col_d]].dropna()
    lo = (sector_center_deg - 11.25) % 360
    hi = (sector_center_deg + 11.25) % 360

    def _in_sector(mean_dir: float) -> bool:
        if not np.isfinite(mean_dir):
            return False
        d = mean_dir % 360.0
        if lo <= hi:
            return lo <= d <= hi
        return d >= lo or d <= hi

    ti_h = _hourly_ti_series(wide, height)
    rows = []
    for t, g in df.groupby(df["data_time"].dt.floor("h")):
        md = circular_mean_deg(g[col_d])
        if _in_sector(md):
            if t in ti_h.index and np.isfinite(ti_h.loc[t]):
                rows.append(float(ti_h.loc[t]))
    return float(np.mean(rows)) if rows else float("nan")


def shear_exponent_matrix(mean_speeds: dict[int, float]) -> pd.DataFrame:
    """
    表 2.5-3 风格：行、列为测风高度（m），α_ij = ln(V_i/V_j)/ln(z_i/z_j)（z_i>z_j），
    与幂律 v(z)=v(z_ref)·(z/z_ref)^α 的层间等效切变指数一致。
    """
    hs = sorted(mean_speeds.keys(), reverse=True)
    mat = pd.DataFrame(index=hs, columns=hs, dtype=object)
    for zi in hs:
        for zj in hs:
            if zi <= zj:
                mat.loc[zi, zj] = "/"
                continue
            vi, vj = mean_speeds[zi], mean_speeds[zj]
            if vi <= 0 or vj <= 0:
                mat.loc[zi, zj] = "/"
            else:
                mat.loc[zi, zj] = round(np.log(vi / vj) / np.log(zi / zj), 4)
    return mat


def log_log_shear_fit(mean_speeds: dict[int, float]) -> tuple[float, float, float]:
    """ln v ~ ln z 线性回归，斜率即整体风切变指数，返回 alpha, R2, 拟合平均风速（70m 预测可选）。"""
    zs = np.array(sorted(mean_speeds.keys()), dtype=float)
    vs = np.array([mean_speeds[int(z)] for z in zs], dtype=float)
    m = (zs > 0) & (vs > 0)
    zs, vs = zs[m], vs[m]
    if len(zs) < 2:
        return float("nan"), float("nan"), float("nan")
    lx, ly = np.log(zs), np.log(vs)
    from scipy.stats import linregress

    slope, intercept, r_value, _, _ = linregress(lx, ly)
    return float(slope), float(r_value**2), float(np.exp(intercept))


def hourly_mean_speeds(wide: pd.DataFrame) -> pd.DataFrame:
    """各高度逐小时平均风速（用于层间差检验）。"""
    cols = [c for c in wide.columns if c.startswith("speed_") and c.endswith("m")]
    if not cols:
        return pd.DataFrame()
    df = wide[["data_time"] + cols].set_index("data_time")
    return df.groupby(pd.Grouper(freq="h")).mean()


def hourly_mean_directions(wide: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in wide.columns if c.startswith("direction_") and c.endswith("m")]
    if not cols:
        return pd.DataFrame()

    def circ_mean_series(g: pd.DataFrame) -> pd.Series:
        return g.apply(circular_mean_deg)

    df = wide[["data_time"] + cols].set_index("data_time")
    out = {}
    for c in cols:
        out[c] = df[c].groupby(pd.Grouper(freq="h")).apply(circular_mean_deg)
    return pd.DataFrame(out)


def nb_cross_height_wind_speed_violations(hourly: pd.DataFrame) -> list[dict]:
    """
    NB/T 31147 合理性（简化）：对小时平均风速，
    高度差 1～20 m：|Δv|<2 m/s；21～40 m：|Δv|<4 m/s。
    本塔层间距为 20 m 与 40 m 组合。
    """
    pairs = [
        ("speed_10m", "speed_30m", 20),
        ("speed_30m", "speed_50m", 20),
        ("speed_50m", "speed_70m", 20),
        ("speed_10m", "speed_50m", 40),
        ("speed_30m", "speed_70m", 40),
    ]
    rows = []
    for c1, c2, dz in pairs:
        if c1 not in hourly.columns or c2 not in hourly.columns:
            continue
        dv = (hourly[c2] - hourly[c1]).abs()
        lim = 2.0 if dz <= 20 else 4.0
        cnt = int((dv > lim).sum())
        rows.append({"层对": f"{c1.replace('speed_','').replace('m','')}–{c2.replace('speed_','').replace('m','')} m", "Δz_m": dz, "阈值_m_s": lim, "超标时次数": cnt})
    return rows


def nb_cross_height_direction_violations(hourly_dir: pd.DataFrame) -> list[dict]:
    """高度差 1～20 m：平均风向差 <22.5°（小时尺度）。"""
    pairs = [
        ("direction_10m", "direction_30m", 20),
        ("direction_30m", "direction_50m", 20),
        ("direction_50m", "direction_70m", 20),
    ]
    rows = []

    def ang_diff(a, b):
        d = (a - b + 180.0) % 360.0 - 180.0
        return np.abs(d)

    for c1, c2, dz in pairs:
        if c1 not in hourly_dir.columns or c2 not in hourly_dir.columns:
            continue
        dd = ang_diff(hourly_dir[c1], hourly_dir[c2])
        cnt = int((dd >= 22.5).sum())
        rows.append({"层对": f"{c1}–{c2}", "Δz_m": dz, "阈值_deg": 22.5, "超标时次数": cnt})
    return rows


def merge_missing_intervals(timestamps: list[pd.Timestamp]) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    if not timestamps:
        return []
    ts = sorted(set(timestamps))
    blocks = []
    s = ts[0]
    prev = ts[0]
    for t in ts[1:]:
        if (t - prev) > pd.Timedelta("20min"):
            blocks.append((s, prev))
            s = t
        prev = t
    blocks.append((s, prev))
    return blocks


def multilayer_gap_intervals(
    long: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp, speed_layers: list[int] | None = None
) -> pd.DataFrame:
    """
    统计「同一时刻各参与统计层均未有效观测风速」的缺测时段，用于表 2.4-2 风格描述。
    speed_layers 缺省为 10/30/50/70，亦可按塔实际观测层传入。
    """
    sub = long[(long["data_time"] >= t0) & (long["data_time"] <= t1)].copy()
    exp_layers = list(speed_layers) if speed_layers else [10, 30, 50, 70]
    piv = sub.pivot_table(index="data_time", columns="layer", values="speed", aggfunc="first")
    idx = pd.date_range(t0, t1, freq="15min")
    piv = piv.reindex(idx)
    ok = np.ones(len(piv), dtype=bool)
    for h in exp_layers:
        col_ok = np.zeros(len(piv), dtype=bool)
        if h in piv.columns:
            s = piv[h].astype(float)
            col_ok = s.notna().to_numpy() & np.isfinite(s.to_numpy())
        ok &= col_ok
    bad_times = [pd.Timestamp(t) for t in piv.index[~ok]]
    ivs = merge_missing_intervals(bad_times)
    recs = []
    for a, b in ivs[:30]:
        dur_h = (b - a).total_seconds() / 3600.0 + 0.25
        layer_tag = "/".join(f"{h}" for h in exp_layers) + " m"
        recs.append({"缺测起始": a.strftime("%Y-%m-%d %H:%M"), "缺测结束": b.strftime("%Y-%m-%d %H:%M"), "涉及高度": layer_tag, "缺测约_h": round(dur_h, 2)})
    return pd.DataFrame(recs)


def hourly_adjacent_jump_violations(hourly: pd.DataFrame, max_delta: float = 6.0) -> pd.DataFrame:
    """（4）相邻小时平均风速变化大于 max_delta m/s 的次数（分高度）。"""
    rows = []
    for c in hourly.columns:
        dv = hourly[c].diff().abs()
        rows.append({"高度": c.replace("speed_", "").replace("m", ""), "相邻小时|ΔV|>6次数": int((dv > max_delta).sum())})
    return pd.DataFrame(rows)


def consecutive_steady_hours_violation(hourly: pd.DataFrame, height: int, v_min: float = 5.0, n_h: int = 6) -> int:
    """（3）小时平均风速>v_min 且风速、风向连续 n_h 小时不变（简化判据）。"""
    cs, cd = f"speed_{height}m", f"direction_{height}m"
    if cs not in hourly.columns or cd not in hourly.columns:
        return 0
    bad = 0
    i = 0
    idx = hourly.index
    while i < len(hourly):
        if hourly.iloc[i][cs] <= v_min:
            i += 1
            continue
        j = i
        v0, d0 = hourly.iloc[i][cs], hourly.iloc[i][cd]
        while (
            j < len(hourly)
            and hourly.iloc[j][cs] > v_min
            and float(hourly.iloc[j][cs]) == float(v0)
            and float(hourly.iloc[j][cd]) == float(d0)
        ):
            j += 1
        seg = j - i
        if seg >= n_h:
            bad += seg - n_h + 1
        i = j
    return int(bad)
