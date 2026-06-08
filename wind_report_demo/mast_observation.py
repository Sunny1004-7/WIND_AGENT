"""
根据宽表原始数据推断各高度是否具备有效风速、风向观测，用于表 2.4-1 与图件条件输出。
判定「未观测/无效」：列缺失；或有效样本过少；或风速/风向近似全为常数 0（占位）。
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .metrics import wind_rose_stats

# 至少该数量的非缺测样本才认为该层「有列」；全零或近常数另行判定
_MIN_SAMPLES = 48
_ZERO_SPEED_TOL = 1e-3
_ZERO_DIR_TOL = 1e-3


def _layer_heights_from_wide(wide: pd.DataFrame) -> list[int]:
    hs = []
    for c in wide.columns:
        if c.startswith("speed_") and c.endswith("m"):
            try:
                hs.append(int(c.replace("speed_", "").replace("m", "")))
            except ValueError:
                continue
    return sorted(set(hs))


def infer_observation_capabilities(wide_raw: pd.DataFrame, candidate_heights: list[int] | None = None) -> dict[str, Any]:
    """
    返回:
      heights_in_file: Excel 宽表中出现的层高
      heights_speed: 用于风速/风功率等统计的有效层高（降序输出时在外部 sorted）
      heights_rose: 同时具备有效风速+风向、可绘制玫瑰图的层高
      observation_element_text: 写入表 2.4-1「观测要素」的摘要句
      notes: 短说明列表（可插入 2.4.1 正文）
      gap_speed_layers: 用于「多层同时缺测」判定的层高列表（与完整率一致）
    """
    if candidate_heights is None:
        candidate_heights = [10, 30, 50, 70]

    heights_in_file = _layer_heights_from_wide(wide_raw)
    if not heights_in_file:
        heights_in_file = list(candidate_heights)

    heights_speed: list[int] = []
    heights_rose: list[int] = []
    notes: list[str] = []

    for h in sorted(heights_in_file):
        cs, cd = f"speed_{h}m", f"direction_{h}m"
        sp_ok = False
        dr_ok = False

        if cs not in wide_raw.columns:
            notes.append(f"{h} m：数据文件中无风速列，本报告不统计该层。")
        else:
            s = pd.to_numeric(wide_raw[cs], errors="coerce")
            m = s.notna() & np.isfinite(s.to_numpy())
            n = int(m.sum())
            if n < _MIN_SAMPLES:
                notes.append(f"{h} m：有效风速样本过少（n={n}），不按有效观测层使用。")
            elif float(s[m].abs().max()) <= _ZERO_SPEED_TOL and float(s[m].std()) <= _ZERO_SPEED_TOL:
                notes.append(f"{h} m：风速序列近似全为 0，视为未有效观测风速，相关图、表从略。")
            else:
                sp_ok = True
                heights_speed.append(h)

        if cd not in wide_raw.columns:
            if sp_ok:
                notes.append(f"{h} m：无风向列，不绘制该层风向/风能玫瑰图。")
        else:
            d = pd.to_numeric(wide_raw[cd], errors="coerce")
            md = d.notna() & np.isfinite(d.to_numpy())
            nd = int(md.sum())
            if nd < _MIN_SAMPLES:
                notes.append(f"{h} m：有效风向样本过少，不绘制该层玫瑰图。")
            elif float(d[md].abs().max()) <= _ZERO_DIR_TOL and float(d[md].std()) <= _ZERO_DIR_TOL:
                notes.append(f"{h} m：风向序列近似全为 0，不按有效风向处理，不绘制该层玫瑰图。")
            else:
                dr_ok = True

        if sp_ok and dr_ok:
            heights_rose.append(h)

    # 观测要素摘要（贴近可研表述）
    spd_s = "、".join(f"{h} m" for h in sorted(heights_speed)) if heights_speed else "（无有效风速层）"
    dr_s = "、".join(f"{h} m" for h in sorted(heights_rose)) if heights_rose else "（无有效风向层）"
    met_parts = []
    if {"temperature_10", "humidity_10", "pressure_kpa"} <= set(wide_raw.columns):
        met_parts.append("10 m 气温、相对湿度、气压（由 10 m 层记录）")
    observation_element_text = f"风速：{spd_s}；风向：{dr_s}"
    if met_parts:
        observation_element_text += "；" + "；".join(met_parts)

    gap_speed_layers = sorted(heights_speed) if heights_speed else sorted(heights_in_file)

    return {
        "heights_in_file": sorted(heights_in_file),
        "heights_speed": sorted(heights_speed),
        "heights_rose": sorted(heights_rose),
        "observation_element_text": observation_element_text,
        "notes": notes,
        "gap_speed_layers": gap_speed_layers,
    }


def dominant_sector_center_deg(wide: pd.DataFrame, heights_rose: list[int]) -> float:
    """取可绘制玫瑰的最高层主导风向扇区中心角（度），用于湍流「主导扇区」近似。"""
    for h in sorted(heights_rose, reverse=True):
        cd, cs = f"direction_{h}m", f"speed_{h}m"
        if cd not in wide.columns or cs not in wide.columns:
            continue
        st = wind_rose_stats(wide[cd], wide[cs])
        if st.empty:
            continue
        i0 = int(np.argmax(st["freq_pct"].to_numpy()))
        return float(st["dir_deg"].iloc[i0])
    return 0.0
