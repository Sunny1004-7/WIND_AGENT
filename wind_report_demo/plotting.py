from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import wind_rose_stats


def _setup_cn_font():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def plot_wind_rose(direction: pd.Series, speed: pd.Series, title: str, out_path: Path, energy: bool = False):
    _setup_cn_font()
    st = wind_rose_stats(direction, speed)
    if st.empty:
        return None
    theta = np.deg2rad(st["dir_deg"].to_numpy())
    r = st["energy_pct"].to_numpy() if energy else st["freq_pct"].to_numpy()
    width = np.deg2rad(22.5)
    fig = plt.figure(figsize=(5.8, 5.8))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.bar(theta, r, width=width, bottom=0.0, align="center", edgecolor="k", linewidth=0.25, color="#4C72B0", alpha=0.85)
    ax.set_title(title, pad=14, fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_dual_rose_freq_energy(direction: pd.Series, speed: pd.Series, title: str, out_path: Path):
    """同高度年风向频率 + 年风能频率（左右子图），对应示例图 2.6-1 / 2.6-2 形式。"""
    _setup_cn_font()
    st = wind_rose_stats(direction, speed)
    if st.empty:
        return None
    theta = np.deg2rad(st["dir_deg"].to_numpy())
    width = np.deg2rad(22.5)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.5, 5.6), subplot_kw=dict(projection="polar"))
    for ax, r, ttl in (
        (ax0, st["freq_pct"].to_numpy(), "风向频率（%）"),
        (ax1, st["energy_pct"].to_numpy(), "风能频率（%）"),
    ):
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.bar(theta, r, width=width, bottom=0.0, align="center", edgecolor="k", linewidth=0.2, alpha=0.85)
        ax.set_title(ttl, fontsize=10)
    fig.suptitle(title, fontsize=12, y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_monthly_rose_grid(
    wide: pd.DataFrame,
    height: int,
    energy: bool,
    out_path: Path,
    suptitle: str,
    *,
    figsize: tuple[float, float] = (12.45, 9.45),
    dpi: int = 138,
):
    """12 个月子图 3×4；画布相对历史默认 (14.5×11) 略缩小，便于 Word 排版。"""
    _setup_cn_font()
    col_d, col_s = f"direction_{height}m", f"speed_{height}m"
    if col_d not in wide.columns:
        return None
    fig, axes = plt.subplots(3, 4, figsize=figsize, subplot_kw=dict(projection="polar"))
    for m in range(1, 13):
        ax = axes.flat[m - 1]
        sub = wide[wide["data_time"].dt.month == m]
        st = wind_rose_stats(sub[col_d], sub[col_s])
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        if st.empty:
            ax.set_title(f"{m}月（无）", fontsize=9)
            continue
        theta = np.deg2rad(st["dir_deg"].to_numpy())
        r = st["energy_pct"].to_numpy() if energy else st["freq_pct"].to_numpy()
        ax.bar(theta, r, width=np.deg2rad(22.5), bottom=0.0, align="center", edgecolor="k", linewidth=0.15, alpha=0.85)
        ax.set_title(f"{m}月", fontsize=9)
    fig.suptitle(suptitle, fontsize=11.5, y=0.98)
    plt.subplots_adjust(hspace=0.35, wspace=0.26, top=0.92)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_monthly_lines(
    df: pd.DataFrame,
    heights: list[int],
    title: str,
    out_path: Path,
    ylabel: str = "m/s",
    value_prefix: str = "v",
):
    _setup_cn_font()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for h in heights:
        col = f"{value_prefix}{h}"
        if col in df.columns:
            ax.plot(df["month"], df[col], marker="o", ms=4, label=f"{h} m")
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("月份")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_monthly_speed_and_power(monthly: pd.DataFrame, heights: list[int], title: str, out_path: Path):
    """双纵轴：风速与风功率密度年内变化（对应示例图 2.6-9 类）。"""
    _setup_cn_font()
    fig, ax1 = plt.subplots(figsize=(10.5, 5.0))
    ax1.set_xlabel("月份")
    ax1.set_ylabel("平均风速（m/s）", color="tab:blue")
    for h in heights:
        c = f"v{h}"
        if c in monthly.columns:
            ax1.plot(monthly["month"], monthly[c], marker="o", ms=3, label=f"v {h} m")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.grid(True, alpha=0.25)
    ax2 = ax1.twinx()
    ax2.set_ylabel("平均风功率密度（W/m²）", color="tab:red")
    for h in heights:
        c = f"g{h}"
        if c in monthly.columns:
            ax2.plot(monthly["month"], monthly[c], marker="s", ms=3, linestyle="--", label=f"G {h} m")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="upper right", fontsize=8, ncol=2)
    ax1.set_xticks(range(1, 13))
    fig.suptitle(title, fontsize=11, y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_diurnal_speed_and_power(diurnal: pd.DataFrame, heights: list[int], title: str, out_path: Path):
    _setup_cn_font()
    fig, ax1 = plt.subplots(figsize=(10.5, 5.0))
    ax1.set_xlabel("小时（本地时）")
    ax1.set_ylabel("平均风速（m/s）", color="tab:blue")
    for h in heights:
        c = f"v{h}"
        if c in diurnal.columns:
            ax1.plot(diurnal["hour"], diurnal[c], marker="o", ms=3, label=f"v {h} m")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.set_xticks(range(0, 24))
    ax1.grid(True, alpha=0.25)
    ax2 = ax1.twinx()
    ax2.set_ylabel("平均风功率密度（W/m²）", color="tab:red")
    for h in heights:
        c = f"g{h}"
        if c in diurnal.columns:
            ax2.plot(diurnal["hour"], diurnal[c], marker="s", ms=3, linestyle="--", label=f"G {h} m")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="upper right", fontsize=8, ncol=2)
    fig.suptitle(title, fontsize=11, y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_speed_energy_bar_dual(speed: pd.Series, title: str, out_path: Path):
    """风速频率 + 风能频率直方图（对应示例 2.6.4 图件）。"""
    from .metrics import speed_bin_distribution

    _setup_cn_font()
    df = speed_bin_distribution(speed, bins=30)
    if df.empty:
        return None
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10, 7.2), sharex=True)
    x = df["bin_ms"].to_numpy()
    ax0.bar(x, df["speed_freq_pct"], width=0.85, color="steelblue", edgecolor="k", linewidth=0.2)
    ax0.set_ylabel("风速频率（%）")
    ax0.set_title(title + " — 风速频率分布", fontsize=11)
    ax0.grid(True, axis="y", alpha=0.25)
    ax1.bar(x, df["energy_freq_pct"], width=0.85, color="darkorange", edgecolor="k", linewidth=0.2)
    ax1.set_xlabel("风速区间代表值（m/s，区间 [i−0.5, i+0.5)）")
    ax1.set_ylabel("风能频率（%）")
    ax1.set_title("风能频率分布", fontsize=11)
    ax1.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_weibull_hist(speed: pd.Series, shape: float, scale: float, title: str, out_path: Path):
    _setup_cn_font()
    v = speed.dropna().values
    v = v[(v > 0) & (v < 40)]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bins = np.arange(0, 25.5, 0.5)
    ax.hist(v, bins=bins, density=True, alpha=0.65, color="steelblue", edgecolor="k", linewidth=0.2, label="观测频率密度")
    if np.isfinite(shape) and np.isfinite(scale) and shape > 0 and scale > 0:
        x = np.linspace(0.1, 25, 200)
        from scipy.stats import weibull_min

        pdf = weibull_min.pdf(x, shape, loc=0, scale=scale)
        ax.plot(x, pdf, "r-", lw=2, label=f"Weibull 拟合：k={shape:.3f}，A={scale:.3f} m/s")
    ax.set_xlabel("风速（m/s）")
    ax.set_ylabel("概率密度")
    ax.set_title(title)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_shear_profile(means: dict[int, float], title: str, out_path: Path):
    _setup_cn_font()
    hs = sorted(means)
    vs = [means[h] for h in hs]
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.plot(vs, hs, "o-", markersize=7, color="#333333")
    ax.set_xlabel("年平均风速（m/s）")
    ax.set_ylabel("高度（m）")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path
