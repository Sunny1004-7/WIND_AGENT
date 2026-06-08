from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .build_word import build_document
from .docx_to_pdf import docx_to_pdf
from .config import ROOT, STANDARDS_BLOCK, find_mast_excel
from .data_loader import load_mast_long, long_to_wide
from .mast_observation import dominant_sector_center_deg, infer_observation_capabilities
from .llm_narrative import enrich_report_bundle, generate_narratives, split_paragraphs
from .metrics import (
    diurnal_mean_speed_power,
    monthly_mean_speed_power,
    speed_bin_wide_table,
    weibull_fit,
    wind_rose_stats,
)
from .plotting import (
    plot_diurnal_speed_and_power,
    plot_dual_rose_freq_energy,
    plot_monthly_rose_grid,
    plot_monthly_speed_and_power,
    plot_shear_profile,
    plot_speed_energy_bar_dual,
    plot_weibull_hist,
)
from .qc_analysis import completeness_by_height, consecutive_unchanged_hours, drop_invalid, qc_flags
from .wind_calculations import (
    air_density_ideal_gas_kg_m3,
    air_density_with_humidity_kg_m3,
    hourly_adjacent_jump_violations,
    hourly_mean_directions,
    hourly_mean_speeds,
    log_log_shear_fit,
    mean_wind_power_density_w_m2,
    multilayer_gap_intervals,
    nb_cross_height_direction_violations,
    nb_cross_height_wind_speed_violations,
    shear_exponent_matrix,
    turbulence_dominant_sector,
    turbulence_mean_and_at_v15,
)


def _hourly_std_ge_10_count(wide: pd.DataFrame, height: int) -> int:
    """（8）小时平均风速>5 m/s 且该小时 15 min 样本标准差≥10 m/s 的小时个数。"""
    col = f"speed_{height}m"
    if col not in wide.columns:
        return 0
    df = wide[["data_time", col]].dropna()
    cnt = 0
    for _, g in df.groupby(df["data_time"].dt.floor("h")):
        if len(g) < 2:
            continue
        mu = float(g[col].mean())
        if mu <= 5.0:
            continue
        if float(g[col].std(ddof=1)) >= 10.0:
            cnt += 1
    return cnt


def _mean_speeds(wide: pd.DataFrame, heights: list[int]) -> dict[int, float]:
    out = {}
    for h in heights:
        c = f"speed_{h}m"
        if c in wide.columns:
            out[h] = float(wide[c].mean(skipna=True))
    return out


def _table_251(wide: pd.DataFrame, heights: list[int], tower: str) -> pd.DataFrame:
    rho = wide["_rho"]
    hs = sorted([h for h in heights if f"speed_{h}m" in wide.columns], reverse=True)
    row_v: dict = {"测风塔": tower, "项目": "风速（m/s）"}
    row_g: dict = {"测风塔": tower, "项目": "风功率密度（W/m²）"}
    for h in hs:
        c = f"speed_{h}m"
        v = float(wide[c].mean(skipna=True))
        g = mean_wind_power_density_w_m2(wide[c], rho)
        row_v[f"{h} m"] = round(v, 3)
        row_g[f"{h} m"] = round(g, 2)
    return pd.DataFrame([row_v, row_g])


def _table_252(wide: pd.DataFrame, tower: str, dom_center: float, heights: list[int]) -> pd.DataFrame:
    rows = []
    hs = sorted([h for h in heights if f"speed_{h}m" in wide.columns], reverse=True)
    for h in hs:
        c = f"speed_{h}m"
        if c not in wide.columns:
            continue
        ti, ti15 = turbulence_mean_and_at_v15(wide, h)
        ti_dom = turbulence_dominant_sector(wide, h, dom_center)
        rows.append(
            {
                "测风塔": tower,
                "测风高度": f"{h} m",
                "湍流强度（小时近似）": round(ti, 4) if np.isfinite(ti) else "—",
                "V=15 m/s 湍流强度": round(ti15, 4) if np.isfinite(ti15) else "—",
                "主导风向湍流强度": round(ti_dom, 4) if np.isfinite(ti_dom) else "—",
            }
        )
    return pd.DataFrame(rows)


def _monthly_tables(monthly: pd.DataFrame, heights: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols_v = ["月份"] + [f"风速{h} m" for h in heights if f"v{h}" in monthly.columns]
    cols_g = ["月份"] + [f"风功率密度{h} m" for h in heights if f"g{h}" in monthly.columns]
    mv = monthly[["month"] + [f"v{h}" for h in heights if f"v{h}" in monthly.columns]].copy()
    mv.columns = cols_v
    mg = monthly[["month"] + [f"g{h}" for h in heights if f"g{h}" in monthly.columns]].copy()
    mg.columns = cols_g
    return mv, mg


def _diurnal_table(diurnal: pd.DataFrame, heights: list[int]) -> pd.DataFrame:
    cols = ["小时"]
    for h in heights:
        if f"v{h}" in diurnal.columns:
            cols.append(f"v_{h}m")
        if f"g{h}" in diurnal.columns:
            cols.append(f"G_{h}m")
    use = ["hour"] + [c for c in diurnal.columns if c.startswith("v") or c.startswith("g")]
    d = diurnal[use].copy()
    d.rename(columns={"hour": "小时"}, inplace=True)
    return d


def _wind_freq_table(wide: pd.DataFrame, heights: list[int]) -> pd.DataFrame:
    merged = None
    for h in heights:
        c_d, c_s = f"direction_{h}m", f"speed_{h}m"
        if c_d not in wide.columns:
            continue
        st = wind_rose_stats(wide[c_d], wide[c_s])
        if st.empty:
            continue
        chunk = st.set_index("sector")[["freq_pct", "energy_pct"]].rename(
            columns={"freq_pct": f"{h} m风向频率_%", "energy_pct": f"{h} m风能频率_%"}
        )
        merged = chunk if merged is None else merged.join(chunk, how="outer")
    if merged is None:
        return pd.DataFrame()
    return merged.reset_index().rename(columns={"sector": "风向"})


def _build_bundle(
    wide: pd.DataFrame,
    wide_raw: pd.DataFrame,
    long_win: pd.DataFrame,
    t0: pd.Timestamp,
    t1: pd.Timestamp,
    heights: list[int],
    chart_dir: Path,
    tower_id: str,
    narratives: dict[str, list[str]],
    obs_meta: dict,
) -> dict:
    chart_dir.mkdir(parents=True, exist_ok=True)

    means = _mean_speeds(wide, heights)
    heights_rose = list(obs_meta.get("heights_rose") or [])
    dom_center = dominant_sector_center_deg(wide, heights_rose)

    shear_mat = shear_exponent_matrix(means)
    alpha_fit, r2_fit, _ = log_log_shear_fit(means)

    hourly = hourly_mean_speeds(wide)
    hourly_d = hourly_mean_directions(wide)
    jump_df = hourly_adjacent_jump_violations(hourly)
    nb_spd = nb_cross_height_wind_speed_violations(hourly)
    nb_dir = nb_cross_height_direction_violations(hourly_d)

    comp = completeness_by_height(long_win, t0, t1)
    qf_raw = qc_flags(wide_raw)
    gap_layers = obs_meta.get("gap_speed_layers") or [10, 30, 50, 70]
    gap_df = multilayer_gap_intervals(long_win, t0, t1, speed_layers=gap_layers)

    qc_rows = []
    for _, r in comp.iterrows():
        h = int(r["height_m"])
        qc_rows.append(
            {
                "项目": f"{h} m 完整率",
                "结果": f"{r['complete_rate_pct']} %（缺测 {r['missing']} / {r['expected']}）",
            }
        )
    qc_rows.append({"项目": "原始不合理（范围）条数·分高度", "结果": str({k: v["invalid_speed_dir"] for k, v in qf_raw["per_height"].items()})})
    for _, row in jump_df.iterrows():
        qc_rows.append({"项目": f"相邻小时|ΔV|>6 m/s（{row['高度']} m）", "结果": f"{row['相邻小时|ΔV|>6次数']} 次"})
    for r in nb_spd:
        qc_rows.append({"项目": f"层间小时风速差超标 {r['层对']}（Δz={r['Δz_m']} m）", "结果": f"{r['超标时次数']} 次"})
    for r in nb_dir:
        qc_rows.append({"项目": f"层间小时风向差≥{r['阈值_deg']}°（{r['层对']}）", "结果": f"{r['超标时次数']} 次"})
    for h in heights:
        qc_rows.append(
            {
                "项目": f"（8）小时段 σ≥10 m/s 且小时均值>5 m/s（{h} m）",
                "结果": f"{_hourly_std_ge_10_count(wide, h)} 次",
            }
        )
        qc_rows.append(
            {
                "项目": f"（3）>5 m/s 连续 6 h 风速风向不变可疑（{h} m）",
                "结果": f"{consecutive_unchanged_hours(wide, h)} 次",
            }
        )
    qc_df = pd.DataFrame(qc_rows)

    min_cr = float(comp["complete_rate_pct"].min()) if len(comp) else float("nan")

    wide["_rho"] = air_density_with_humidity_kg_m3(wide["pressure_kpa"], wide["temperature_10"], wide["humidity_10"])
    monthly = monthly_mean_speed_power(wide, heights)
    diurnal = diurnal_mean_speed_power(wide, heights)
    mv, mg = _monthly_tables(monthly, heights)
    dtab = _diurnal_table(diurnal, heights)

    rho_mean = float(wide["_rho"].mean(skipna=True))
    rho_dry_mean = float(np.nanmean(air_density_ideal_gas_kg_m3(wide["pressure_kpa"], wide["temperature_10"])))

    hs_desc = sorted(heights, reverse=True)
    h_ref = hs_desc[0] if hs_desc else 70
    h_sec = hs_desc[1] if len(hs_desc) > 1 else None
    col_ref = f"speed_{h_ref}m"
    k1, A1 = weibull_fit(wide[col_ref])
    u1 = means.get(h_ref, float("nan"))
    g1 = mean_wind_power_density_w_m2(wide[col_ref], wide["_rho"])
    k2, A2 = float("nan"), float("nan")
    u2, g2 = float("nan"), float("nan")
    if h_sec is not None:
        col_sec = f"speed_{h_sec}m"
        k2, A2 = weibull_fit(wide[col_sec])
        u2 = means.get(h_sec, float("nan"))
        g2 = mean_wind_power_density_w_m2(wide[col_sec], wide["_rho"])

    eff_rows = []
    for h in heights:
        c = f"speed_{h}m"
        v = wide[c].dropna()
        m = (v >= 3) & (v <= 25)
        hrs = float(m.sum() * 0.25)
        spd_pct = float(100 * m.sum() / len(v)) if len(v) else 0.0
        e_all = float((v**3).sum())
        e_eff = float((v[m] ** 3).sum()) if m.any() else 0.0
        en_pct = float(100 * e_eff / e_all) if e_all > 0 else 0.0
        eff_rows.append({"高度_m": h, "有效风速小时数_h": round(hrs, 2), "风速段占比_%": round(spd_pct, 2), "风能占比_%": round(en_pct, 2)})
    eff_df = pd.DataFrame(eff_rows)

    bin_wide = speed_bin_wide_table(wide, heights, max_bin=30)

    fig_n = [1]

    def _next_fig2_title(suffix: str) -> str:
        t = f"图 2.6-{fig_n[0]}  {suffix}"
        fig_n[0] += 1
        return t

    # —— 图件 2.6.x：编号随实际输出图件顺序递增；玫瑰图仅 heights_rose ——
    figs_261 = []
    for h in sorted(heights_rose):
        cd, cs = f"direction_{h}m", f"speed_{h}m"
        if cd not in wide.columns or cs not in wide.columns:
            continue
        p = plot_dual_rose_freq_energy(
            wide[cd], wide[cs], f"EEE2104 测风塔 {h} m 高度年风向/风能玫瑰", chart_dir / f"rose_{h}m_dual.png"
        )
        if p:
            figs_261.append((_next_fig2_title(f"测风塔 {h} m 高度年风向与风能玫瑰图"), Path(p), 13.8))
    for h in sorted(heights_rose):
        for eng, lab in ((False, "各月风向玫瑰图"), (True, "各月风能玫瑰图")):
            outp = chart_dir / f"rose_month_{h}m_{'eng' if eng else 'dir'}.png"
            gm = plot_monthly_rose_grid(wide, h, eng, outp, f"EEE2104 测风塔 {h} m {lab}")
            if gm:
                # 较 15.5 cm 原版略窄，便于两图上下同页
                figs_261.append((_next_fig2_title(f"{h} m {lab}"), Path(gm), 12.5))

    figs_262 = []
    pm = plot_monthly_speed_and_power(monthly, heights, "各高度月平均风速与风功率密度年内变化", chart_dir / "monthly_vg_dual.png")
    if pm:
        figs_262.append((_next_fig2_title("月平均风速与风功率密度变化（双纵轴）"), Path(pm), 15.5))

    figs_263 = []
    pd_ = plot_diurnal_speed_and_power(diurnal, heights, "各高度日平均风速与风功率密度变化", chart_dir / "diurnal_vg_dual.png")
    if pd_:
        figs_263.append((_next_fig2_title("日平均风速与风功率密度变化（双纵轴）"), Path(pd_), 15.5))

    figs_264 = []
    pb_ref = plot_speed_energy_bar_dual(wide[col_ref], f"{h_ref} m 高度", chart_dir / f"hist_v_e_{h_ref}m.png")
    if pb_ref:
        figs_264.append((_next_fig2_title(f"{h_ref} m 风速与风能频率分布直方图"), Path(pb_ref), 13.5))

    figs_265 = []
    wei_fig_nums: list[int] = []
    pw1 = plot_weibull_hist(wide[col_ref], k1, A1, f"{h_ref} m 高度风速频率与威布尔拟合", chart_dir / f"weibull_{h_ref}m.png")
    if pw1:
        figs_265.append((_next_fig2_title(f"{h_ref} m 风速频率曲线及威布尔拟合"), Path(pw1), 14.0))
        wei_fig_nums.append(fig_n[0] - 1)
    if h_sec is not None:
        col_sec = f"speed_{h_sec}m"
        pw2 = plot_weibull_hist(wide[col_sec], k2, A2, f"{h_sec} m 高度风速频率与威布尔拟合", chart_dir / f"weibull_{h_sec}m.png")
        if pw2:
            figs_265.append((_next_fig2_title(f"{h_sec} m 风速频率曲线及威布尔拟合"), Path(pw2), 14.0))
            wei_fig_nums.append(fig_n[0] - 1)

    ps = plot_shear_profile(means, "年平均风速随高度变化", chart_dir / "shear_profile.png")

    tbl_241 = pd.DataFrame(
        [
            {
                "塔号": tower_id,
                "经度": "（未提供）",
                "纬度": "（未提供）",
                "海拔": "（未提供）",
                "观测要素": obs_meta.get("observation_element_text", "—"),
            },
        ]
    )

    rules_2421 = [
        "对测风塔原始数据进行完整性与合理性检验，程序对下列判据自动核查（与行业常用条款对应）：",
        "（1）小时平均风速值范围为 0～40 m/s（由 15 min 数据聚合为小时平均后检验）；",
        "（2）风向值范围为 0°～360°；",
        "（3）当切入风速大于 5.0 m/s 时，风速和风向连续 6 小时无变化（按小时平均序列检查，计数见表）；",
        "（4）相邻小时平均风速变化小于 6.0 m/s（对违反次数分高度统计）；",
        "（5）相隔高度在 1～20 m 条件下平均风速差小于 2 m/s（本塔层间距 20 m，按小时平均风速检验）；",
        "（6）相隔高度在 21～40 m 条件下平均风速差小于 4 m/s（对 10–50 m、30–70 m 等 40 m 层对检验）；",
        "（7）相隔高度在 1～20 m 条件下平均风向差小于 22.5°（对 20 m 层对检验）；",
        "（8）当切入风速大于 5.0 m/s 时，风速标准偏差小于 10 m/s（以小时段内 15 min 样本标准差近似检验，计数见表）。",
    ]

    sec2422 = [
        "a）缺测数据处理：对缺测时段按表 2.4-2 列示；本 Demo 不对缺测进行插补，正式阶段可按同塔多高度相关、参证站相关或前后平均等方法处理。",
        f"b）数据完整率：整塔分析时段内各高度完整率最低为 {min_cr:.3f} %（15 min 序列相对期望格点）；合理性检验分项计数见本次运行目录下 analysis_summary.json 中 qc_checks。",
        "c）不合理风速与风向：对超出（1）（2）范围的样本予以剔除；剔除后参与后续统计（见分析摘要 JSON）。",
    ]

    layer_txt = "、".join(f"{h} m" for h in obs_meta.get("heights_in_file", heights))
    sec2423 = [
        f"本阶段资料为单塔（{tower_id}）在 {layer_txt} 等高度的观测序列；无效或未观测层次已从相关统计与图件中排除。",
        "缺少场内多塔对比及与机位相对位置关系图件；代表性论证应在取得机位坐标、地形及更多测风资料后进一步开展。",
    ]

    sec24_intro = list(narratives.get("sec24") or [])
    sec241_body = [
        f"本次分析使用 {tower_id} 测风塔数据，采样间隔 15 min；各层观测要素及有效性判定见表 2.4-1。",
    ]
    sec241_body.extend(list(obs_meta.get("notes") or []))

    tbl_251 = _table_251(wide, heights, tower_id)
    tbl_252 = _table_252(wide, tower_id, dom_center, heights)

    shear_df_display = shear_mat.copy()
    shear_df_display.index.name = "测风高度_m"
    tbl_253 = shear_df_display.reset_index()

    sec252_formula = [
        "湍流强度定义为 Iₜ = σ / V，其中 σ 为时段内风速标准差，V 为时段平均风速（行业常用定义以 10 min 为基本时段）。",
        "本报告原始数据采样间隔为 15 min，无法直接复原 10 min 统计量；此处 Iₜ 取「同一整点小时内各 15 min 风速」的样本标准差与该小时算术平均风速之比，再对全年有有效小时样本的时段取算术平均，作为工程近似，并在表中标注。",
        "“V=15 m/s 湍流强度”取小时平均风速落在 14.5～15.5 m/s 区间内各小时 Iₜ 的算术平均；“主导风向湍流强度”取主导扇区中心 ±11.25° 内各小时平均风向落入该扇区的小时样本。",
    ]
    sec252_interp = [
        "由上表可见，各高度湍流强度随高度、风速条件变化；正式机组安全性评价应结合 IEC 61400-1 及机组湍流等级进一步校核。",
    ]

    sec253_formula = [
        "风切变幂律关系 v(z)=v(z₀)·(z/z₀)^α；对两层多年平均风速 vᵢ、vⱼ 与高度 zᵢ、zⱼ，有 αᵢⱼ = ln(vᵢ/vⱼ)/ln(zᵢ/zⱼ)（zᵢ>zⱼ），见表 2.5-3。",
    ]
    if len(heights) >= 2 and np.isfinite(alpha_fit) and np.isfinite(r2_fit):
        sec253_formula.append(
            f"另对年平均风速与高度进行 ln v—ln z 线性回归，得综合切变指数 α={alpha_fit:.4f}，相关系数 R²={r2_fit:.4f}（与示例报告“拟合曲线相关系数”同法）。"
        )
    elif len(heights) < 2:
        sec253_formula.append("单层或不完整的多层有效观测时，无法估计层间切变指数矩阵及 ln v—ln z 回归参数。")
    sec253_interp_static = [
        "切变指数随层对变化，应在机组轮毂高度推算时结合选用层位复核。",
    ]

    sec254 = [
        "（1）若具备气象站长序列水汽压，可采用经验公式由气温、气压、相对湿度计算平均空气密度；本 Demo 未接入参证气象站，故该项标注为数据不足。",
        "（2）由测风塔同步气温、气压、相对湿度计算湿空气密度：采用 ρ = (P−0.378e)/(R T)，其中 P 为气压（Pa），e 为水汽压（Pa），由 Magnus 型饱和水汽压与相对湿度估算；相对湿度缺测或为 0 的时段退化为干空气 ρ=P/(R T)。",
        f"（3）本时段测风塔年平均空气密度（按上式）约为 {rho_mean:.4f} kg/m³；若仅干空气近似则为 {rho_dry_mean:.4f} kg/m³。轮毂高度密度推算需结合切变指数与湿度垂直分布，此处仅作说明。",
    ]

    sec2551 = [
        "按 GB/T 18710—2002，将短期测风资料订正到代表年需具备长期参证站或满足相关条件的再分析资料。本 Demo 仅具备单塔 Excel，未接入 ERA5 格点或 30 年以上气象站观测，故 2.5.5.1～2.5.5.3 中与 ERA5 相关之表、图、订正成果不予计算。",
        "正式阶段应补充：① 参证站/再分析资料收集；② 同期相关性检验；③ 分扇区或分象限回归订正；④ 订正前后对比表。",
    ]
    sec2552 = ["因缺少长期参证序列，本节不对测风年相对于多年平均偏大或偏小作出定量判断。"]
    sec2553 = ["因缺少参证与再分析资料，本节不进行代表年订正计算；发电量计算阶段应另行考虑长期订正折减。"]

    sec25_intro = list(narratives.get("sec25") or [])

    sec26_intro = list(narratives.get("sec26") or [])

    tbl_261 = _wind_freq_table(wide, heights_rose)
    sec261_body = [
        "仅对同时具备有效风速与风向序列的高度绘制年、月尺度玫瑰图；其余层次从略。",
        "风向、风能频率按 16 方位统计；风能频率按各扇区内 v³ 权重占全年 v³ 之和的百分比计算。",
    ]

    sec262_note = [
        "下列月平均成果由 2022-01-01—2022-12-31 整年样本统计；风功率密度按 G=mean(0.5ρv³) 与逐时密度 ρ 同步计算。",
    ]
    sec263_body = [
        "日变化统计按地方时 0—23 时各时次 15 min 样本平均；风速与风功率密度同月变化表之口径。",
    ]
    sec264_body = [
        "有效风速段统计按 3～25 m/s（含端点）对 15 min 风速样本计数，小时数 = 样本数×0.25 h。",
        "风速/风能频率分布以 1 m/s 区间 [i−0.5, i+0.5) 划分，风速频率为样本占比，风能频率为各区间 v³ 占全年 v³ 百分比。",
    ]
    sec265_formula_intro = [
        "威布尔分布常用于描述风速频率分布，其概率密度函数形式见下式；式中 k 为形状参数，A 为尺度参数（m/s）。",
    ]
    if len(wei_fig_nums) >= 2:
        wf = f"图 2.6-{wei_fig_nums[-2]}、图 2.6-{wei_fig_nums[-1]}"
    elif len(wei_fig_nums) == 1:
        wf = f"图 2.6-{wei_fig_nums[0]}"
    else:
        wf = "威布尔拟合图（若有）"
    sec265_formula_after = [
        f"本报告采用极大似然法（scipy.stats.weibull_min，floc=0）对剔除无效值后的风速序列估计 k、A；拟合曲线与样本直方图的对照见{wf}。",
    ]
    def _rnum(x: float, nd: int = 4):
        return round(x, nd) if np.isfinite(x) else "—"

    rows265 = [
        {
            "塔号": tower_id,
            "高度": f"{h_ref} m",
            "U（m/s）": _rnum(u1, 4),
            "G（W/m²）": _rnum(g1, 2),
            "k": _rnum(k1, 4),
            "A（m/s）": _rnum(A1, 4),
        },
    ]
    if h_sec is not None and (np.isfinite(k2) or np.isfinite(A2)):
        rows265.append(
            {
                "塔号": tower_id,
                "高度": f"{h_sec} m",
                "U（m/s）": _rnum(u2, 4),
                "G（W/m²）": _rnum(g2, 2),
                "k": _rnum(k2, 4),
                "A（m/s）": _rnum(A2, 4),
            }
        )
    tbl_265 = pd.DataFrame(rows265)

    closing = [
        "（以上为自动生成 Demo，数值与图件以程序计算为准；若与初步设计阶段最终成果不一致，以经审查的正式报告为准。）",
    ]

    bundle = {
        "standards_text": STANDARDS_BLOCK,
        "sec24_intro": sec24_intro,
        "sec241_body": sec241_body,
        "table_241": tbl_241,
        "fig_241_path": None,
        "sec2421_rules": rules_2421,
        "table_242_gap": gap_df if len(gap_df) else pd.DataFrame([{"说明": "无连续四层同时缺测合并段（或缺测已不形成独立区间）"}]),
        "qc_detail": qc_df,
        "sec2422_body": sec2422,
        "sec2423_body": sec2423,
        "sec25_intro": sec25_intro,
        "sec251_body": ["由检验后的数据统计各高度年平均风速与年平均风功率密度，见表 2.5-1。"],
        "table_251": tbl_251,
        "sec252_formula": sec252_formula,
        "table_252": tbl_252,
        "sec252_interp": sec252_interp,
        "sec253_formula": sec253_formula,
        "table_253": tbl_253,
        "sec253_interp": list(sec253_interp_static),
        "fig_253_profile": Path(ps) if ps else None,
        "sec254_body": sec254,
        "table_254": pd.DataFrame(
            [
                {"项目": "参证气象站法（含水汽压）", "结果": "数据不足（未提供气象站长序列）"},
                {"项目": "测湿空气密度年平均值", "结果": f"{rho_mean:.4f} kg/m³"},
                {"项目": "干空气密度年平均值（对照）", "结果": f"{rho_dry_mean:.4f} kg/m³"},
            ]
        ),
        "sec2551_body": sec2551,
        "sec2552_body": sec2552,
        "sec2553_body": sec2553,
        "sec26_intro": sec26_intro,
        "sec261_body": sec261_body,
        "table_261": tbl_261.head(16),
        "obs_heights_rose": heights_rose,
        "obs_heights_speed": heights,
        "figs_261": figs_261,
        "sec262_note": sec262_note,
        "table_262_v": mv,
        "table_262_g": mg,
        "figs_262": figs_262,
        "sec263_body": sec263_body,
        "table_263": dtab,
        "figs_263": figs_263,
        "sec264_body": sec264_body,
        "table_264_eff": eff_df,
        "table_264_bins": bin_wide if len(bin_wide) else pd.DataFrame(),
        "figs_264": figs_264,
        "sec265_formula_intro": sec265_formula_intro,
        "sec265_formula_after": sec265_formula_after,
        "table_265": tbl_265,
        "figs_265": figs_265,
        "sec261_after_figs": [],
        "sec262_after_figs": [],
        "sec263_after_figs": [],
        "sec264_after_figs": [],
        "sec265_after_figs": [],
        "closing": closing,
    }
    return bundle


def _output_run_dir(out_base: Path) -> Path:
    """本地时间在 output 下单层子目录：年_月_日_时_分（零填充，下划线分隔）。"""
    return out_base / datetime.now().strftime("%Y_%m_%d_%H_%M")


def run_all() -> Path:
    out_dir = ROOT / "output"
    run_dir = _output_run_dir(out_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    chart_dir = run_dir

    long_raw = load_mast_long(find_mast_excel())
    t0 = pd.Timestamp("2022-01-01 00:00:00")
    t1 = pd.Timestamp("2022-12-31 23:45:00")
    long_win = long_raw[(long_raw["data_time"] >= t0) & (long_raw["data_time"] <= t1)].copy()

    wide_raw = long_to_wide(long_win)
    obs_meta = infer_observation_capabilities(wide_raw)
    heights = list(obs_meta["heights_speed"])
    if not heights:
        heights = list(obs_meta.get("heights_in_file") or [10, 30, 50, 70])

    wide = drop_invalid(wide_raw.copy())

    stats_core = {
        "tower": "EEE2104",
        "period": f"{t0}—{t1}",
        "mean_speed_by_height": {h: round(v, 2) for h, v in _mean_speeds(wide, heights).items()},
        "observation": {
            "heights_in_file": obs_meta.get("heights_in_file"),
            "heights_speed": obs_meta.get("heights_speed"),
            "heights_rose": obs_meta.get("heights_rose"),
            "observation_element_text": obs_meta.get("observation_element_text"),
            "notes": obs_meta.get("notes"),
        },
    }

    narratives_raw = generate_narratives(stats_core)
    narratives = {k: split_paragraphs(v) for k, v in narratives_raw.items()}

    bundle = _build_bundle(wide, wide_raw, long_win, t0, t1, heights, chart_dir, "EEE2104", narratives, obs_meta)
    qc_detail = bundle.pop("qc_detail", None)
    if qc_detail is not None and len(qc_detail):
        stats_core["qc_checks"] = qc_detail.to_dict(orient="records")

    enrich_report_bundle(bundle)

    out_doc = run_dir / "风能资源测风分析_Demo_2.4-2.6.docx"
    build_document(out_doc, bundle)

    out_pdf = docx_to_pdf(out_doc)

    with open(run_dir / "analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(stats_core, f, ensure_ascii=False, indent=2, default=str)

    print("本次输出目录:", run_dir.resolve())
    print("  Word:", out_doc.resolve())
    if out_pdf is not None:
        print("  PDF:", out_pdf.resolve())
    print("  JSON:", (run_dir / "analysis_summary.json").resolve())
    print("  图表: 同目录下 *.png")
    return out_doc


if __name__ == "__main__":
    run_all()
