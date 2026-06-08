from __future__ import annotations

import json
import re
import time
from typing import Any
from urllib.parse import urlparse

from openai import APIConnectionError, APITimeoutError, OpenAI

from .config import (
    ROOT,
    STANDARDS_BLOCK,
    get_llm_config,
    openai_connect_retry_rounds,
    openai_sdk_max_retries,
    openai_timeout_seconds,
)

# region agent log
_DEBUG_LOG = ROOT / "debug-95947b.log"
_SESSION = "95947b"


def _dbg(message: str, hypothesis_id: str = "", **data: Any) -> None:
    try:
        line = json.dumps(
            {
                "sessionId": _SESSION,
                "timestamp": int(time.time() * 1000),
                "location": "llm_narrative.py",
                "message": message,
                "hypothesisId": hypothesis_id,
                "data": data,
            },
            ensure_ascii=False,
        )
        with open(_DEBUG_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


# endregion


def _client() -> OpenAI:
    cfg = get_llm_config()
    if not cfg["api_key"]:
        raise RuntimeError("未设置 OPENAI_API_KEY，请在 .env 或环境变量中配置。")
    base = cfg["base_url"]
    if not base.endswith("/v1"):
        base = base.rstrip("/") + "/v1"
    timeout_s = openai_timeout_seconds()
    host = urlparse(base).netloc or base
    # region agent log
    _dbg(
        "openai_client_init",
        "H1",
        timeout_s=timeout_s,
        base_host=host,
        model=cfg["model"],
    )
    # endregion
    return OpenAI(
        api_key=cfg["api_key"],
        base_url=base,
        timeout=timeout_s,
        max_retries=openai_sdk_max_retries(),
    )


def _report_writer_system() -> str:
    return (
        "你是电力行业风电场可行性研究报告的专业编写人。"
        "写作需正式、客观、技术准确，与《陆上风电场工程可行性研究报告》体例一致。"
        "不得编造数据中不存在的数字；凡涉及定量结论须以用户给出的表格/JSON 为依据，可对浮点数按工程报告书写惯例四舍五入后写入正文，禁止照抄十余位小数。\n"
        "数值有效位数（全文风格宜统一）：风速（m/s）一般一至两位小数；风功率密度（W/m²）一般取整或一位小数；"
        "占比、频率（%）一般一至两位小数；等效小时、时段小时数可一位小数或整数；威布尔 k、尺度参数 A 等与表格同精度即可（通常各不超过三位小数）。\n"
        "下列规范与文件清单仅供你在内部把握口径与结论边界，严禁在输出正文中逐条抄录、罗列文号或书名，"
        "禁止以「本节依据……《……》」一类套话开篇或独立成段；确有必要时仅用一句概括性表述（如「按行业通用测量与评估方法」），且全篇至多出现一次。\n"
        "（内部参考，勿写入报告正文）\n"
        + STANDARDS_BLOCK
        + "\n输出使用简体中文。不要输出 Markdown 标题符号（不要 #）。"
        "不要以章节编号与标题起笔（禁止单独成段重复「2.4 ……」「2.5 ……」「2.6 ……」等与 Word 已排标题相同的一行）。\n"
        "涉及公式或变量关系时：用叙述或同一行内 Unicode 符号书写，勿使用 LaTeX 的 $...$、\\frac 等；勿与 Word 中已排公式对象重复占位。\n"
        "使用短段落，每段 2~5 句为宜。"
    )


def _chat(system: str, user: str, temperature: float = 0.35) -> str:
    cfg = get_llm_config()
    kwargs = dict(
        model=cfg["model"],
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    t0 = time.monotonic()
    rounds = openai_connect_retry_rounds()
    backoff_s = [0.0, 1.5, 3.0, 6.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0]
    last_conn: Exception | None = None
    resp = None

    # region agent log
    _dbg("chat_attempt_start", "H1", attempt=1, has_temperature=True, user_chars=len(user or ""))
    # endregion

    for round_i in range(rounds):
        if round_i > 0:
            delay = backoff_s[min(round_i, len(backoff_s) - 1)]
            time.sleep(delay)
        client = _client()
        try:
            try:
                resp = client.chat.completions.create(**kwargs, temperature=temperature)
            except APITimeoutError as e:
                # region agent log
                _dbg(
                    "chat_attempt_timeout",
                    "H1",
                    attempt=round_i + 1,
                    elapsed_ms=int((time.monotonic() - t0) * 1000),
                    err_type=type(e).__name__,
                )
                # endregion
                raise
            except APIConnectionError as e:
                last_conn = e
                # region agent log
                _dbg(
                    "chat_connection_retry",
                    "H2",
                    round_i=round_i + 1,
                    rounds=rounds,
                    elapsed_ms=int((time.monotonic() - t0) * 1000),
                    err_type=type(e).__name__,
                    err=str(e)[:300],
                )
                # endregion
                continue
            except Exception as e:
                # region agent log
                _dbg(
                    "chat_attempt_fallback",
                    "H3",
                    attempt=round_i + 1,
                    elapsed_ms=int((time.monotonic() - t0) * 1000),
                    err_type=type(e).__name__,
                )
                # endregion
                t1 = time.monotonic()
                try:
                    resp = client.chat.completions.create(**kwargs)
                except APITimeoutError as e2:
                    # region agent log
                    _dbg(
                        "chat_attempt_timeout",
                        "H1",
                        attempt=round_i + 1,
                        elapsed_ms=int((time.monotonic() - t1) * 1000),
                        err_type=type(e2).__name__,
                    )
                    # endregion
                    raise
                except APIConnectionError as e2:
                    last_conn = e2
                    _dbg(
                        "chat_connection_retry",
                        "H2",
                        round_i=round_i + 1,
                        rounds=rounds,
                        elapsed_ms=int((time.monotonic() - t0) * 1000),
                        err_type=type(e2).__name__,
                        err=str(e2)[:300],
                    )
                    continue
        except APITimeoutError:
            raise
        if resp is not None:
            break

    if resp is None:
        raise RuntimeError(
            f"连接 API 失败，已重试 {rounds} 次（含指数退避）。常见原因：网络不稳定、HTTPS 代理中断 TLS（WinError 10054 / SSL EOF）、"
            "或 OPENAI_BASE_URL 不可达。可尝试：暂时关闭系统代理、检查 VPN、增大 OPENAI_TIMEOUT、将 OPENAI_CONNECT_RETRIES 调至 6～8。"
        ) from last_conn

    # region agent log
    _dbg("chat_attempt_ok", "H1", elapsed_ms=int((time.monotonic() - t0) * 1000), reply_chars=len((resp.choices[0].message.content or "")))
    # endregion
    text = (resp.choices[0].message.content or "").strip()
    if not text:
        raise RuntimeError("LLM 返回空内容，请检查模型与请求参数。")
    return text


def _try_chat(system: str, user: str, temperature: float = 0.35) -> str | None:
    try:
        return _chat(system, user, temperature=temperature)
    except Exception as e:
        _dbg("try_chat_failed", "", err_type=type(e).__name__, err=str(e)[:500])
        return None


def _strip_section_heading_paragraphs(text: str, *headings: str) -> str:
    """去掉与 Word 已排印小节标题重复的首段（模型常误把标题再写一遍）。"""
    norm = lambda s: s.strip().replace("\u3000", " ")
    hs = {norm(h) for h in headings}
    parts = split_paragraphs(text)
    while parts and norm(parts[0]) in hs:
        parts.pop(0)
    return "\n\n".join(parts) if parts else text


def generate_narratives(stats: dict[str, Any]) -> dict[str, str]:
    """
    调用大模型生成与示例可研风格接近的说明性正文；表格与数值以程序计算为准。
    返回各小节 HTML 或纯文本段落（不含标题行）。
    """
    stats_json = json.dumps(stats, ensure_ascii=False, indent=2, default=str)
    sys = _report_writer_system()

    out: dict[str, str] = {}

    out["sec24"] = _strip_section_heading_paragraphs(
        _chat(
            sys,
            "根据下列统计 JSON，撰写「2.4 风电场测风塔及测风资料分析」的正文（不要重复写该节标题行），"
            "结构需包含：测风设备与观测高度概况（塔号、采样间隔、JSON 中 observation 所列各层有效观测情况）；"
            "对原始数据完整性与合理性检验的概括说明（不要罗列规范名称）；"
            "缺测与不合理数据处理原则（插补、剔除等概括即可）；"
            "数据时段与完整率评价；测风塔代表性讨论（Demo 场景下可说明仅依据单塔多高度）。\n\n"
            f"统计 JSON:\n{stats_json}",
        ),
        "2.4 风电场测风塔及测风资料分析",
    )

    out["sec25"] = _strip_section_heading_paragraphs(
        _chat(
            sys,
            "根据 JSON 中的风况指标，撰写「2.5 测风塔风况分析」正文（不要重复写该节标题行），覆盖："
            "各高度年平均风速与风功率密度解释；湍流强度（说明本 Demo 以 1h 内 15min 序列近似）；"
            "风切变幂律与切变指数；由气压、气温推算的空气密度及用于风功率密度计算；"
            "简要说明未开展长期参证站/再分析资料代表年订正，正式阶段可补充。\n\n"
            f"统计 JSON:\n{stats_json}",
        ),
        "2.5 测风塔风况分析",
    )

    out["sec26"] = _strip_section_heading_paragraphs(
        _chat(
            sys,
            "根据 JSON 与玫瑰图、年内变化、日内变化、威布尔参数等，撰写「2.6 测风塔风能资源分析」正文（不要重复写该节标题行），"
            "包括：主风向与主风能方向一致性；各月风速与风功率密度变化趋势；日内变化特征；"
            "3~25m/s 有效风速段占比与等效小时概括；威布尔分布拟合对资源评价意义的简要评述。\n\n"
            f"统计 JSON:\n{stats_json}",
        ),
        "2.6 测风塔风能资源分析",
    )
    return out


def split_paragraphs(text: str) -> list[str]:
    text = re.sub(r"\r\n", "\n", text)
    parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(parts) <= 1:
        parts = [p.strip() for p in text.split("\n") if p.strip()]
    return parts


def _round_df_for_llm(df: Any) -> Any:
    """将送入 LLM 的表格浮点列压到可研常见精度，避免模型逐字照抄长小数。"""
    import pandas as pd

    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return df
    out = df.copy()
    for col in out.columns:
        s = out[col]
        if not pd.api.types.is_numeric_dtype(s):
            continue
        name = str(col)
        if name in ("小时", "月份", "month", "bin_ms", "高度_m"):
            continue
        sf = s.astype(float)
        if "_pct" in name or name.endswith("_%") or "%" in name or "占比" in name or "频率" in name:
            out[col] = sf.round(2)
        elif (name.startswith("v") and len(name) > 1 and name[1].isdigit()) or (
            name.startswith("g") and len(name) > 1 and name[1].isdigit()
        ):
            out[col] = sf.round(2)
        elif "风速" in name:
            out[col] = sf.round(2)
        elif "风功率密度" in name:
            out[col] = sf.round(2)
        elif "有效风速小时" in name or "小时数" in name:
            out[col] = sf.round(1)
        elif name in ("freq_pct", "energy_pct"):
            out[col] = sf.round(2)
        else:
            out[col] = sf.round(3)
    return out


def _df_json_records(df: Any, max_rows: int = 40) -> str:
    import pandas as pd

    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return "[]"
    slim = _round_df_for_llm(df.head(max_rows))
    return slim.to_json(orient="records", force_ascii=False)


def _fig_captions(bundle: dict[str, Any], key: str) -> str:
    rows = bundle.get(key) or []
    return "\n".join(f"- {cap}" for cap, _, _ in rows)


def _fill_default_chart_commentaries(bundle: dict[str, Any]) -> None:
    if not bundle.get("sec261_after_figs"):
        bundle["sec261_after_figs"] = [
            "由年尺度与各月玫瑰图可见，主导风向与主风能方向在各高度上总体一致；随高度升高，扇区风能贡献结构有所调整，机组排布与偏航策略宜结合轮毂高度层资源与入流方向综合论证。"
        ]
    if not bundle.get("sec262_after_figs"):
        bundle["sec262_after_figs"] = [
            "月平均风速与风功率密度年内变化呈明显季节特征；冬春季偏大、夏秋季偏小的格局与区域气候背景相符，容量因子与运维窗口可据此作定性对照。"
        ]
    if not bundle.get("sec263_after_figs"):
        bundle["sec263_after_figs"] = [
            "各高度日平均风速与风功率密度多呈午后至傍晚相对较高、夜间至清晨偏低的日变化形态，对日内出力波动与电网调峰具有参考意义。"
        ]
    if not bundle.get("sec264_after_figs"):
        bundle["sec264_after_figs"] = [
            "由风速与风能频率分布可见，风能主要集中于若干 m/s 区段；有效风速段（3～25 m/s）统计可支撑有效小时与可发电量量级判断，正式阶段宜与代表年订正成果联合使用。"
        ]
    if not bundle.get("sec265_after_figs"):
        bundle["sec265_after_figs"] = [
            "威布尔参数 k、A 反映了风速分布的集中程度与尺度特征；k 较大通常表示分布更集中，A 与平均风速量级相关。拟合曲线与直方图对比可用于检验单峰假设及极端段拟合效果。"
        ]


def enrich_report_bundle(bundle: dict[str, Any]) -> None:
    """
    在表格/图件之后补充基于计算结果的简短分析段落（调用 LLM；失败则保留 _build_bundle 中的默认句或通用兜底）。
    """
    cfg = get_llm_config()
    if not cfg["api_key"]:
        _fill_default_chart_commentaries(bundle)
        return

    sys = _report_writer_system()
    tbl252 = _df_json_records(bundle.get("table_252"))
    tbl253 = _df_json_records(bundle.get("table_253"))
    tbl261 = _df_json_records(bundle.get("table_261"), max_rows=20)
    caps261 = _fig_captions(bundle, "figs_261")
    tbl262v = _df_json_records(bundle.get("table_262_v"))
    tbl263 = _df_json_records(bundle.get("table_263"), max_rows=24)
    tbl264e = _df_json_records(bundle.get("table_264_eff"))
    tbl264b = _df_json_records(bundle.get("table_264_bins"), max_rows=35)
    tbl265 = _df_json_records(bundle.get("table_265"))

    shear_tail = list(bundle.get("sec253_interp") or [])

    t1 = _try_chat(
        sys,
        "下面 JSON 为「表 2.5-2 湍流成果」与「表 2.5-3 风切变指数」的程序计算结果。"
        "请写 2 段中文技术说明（不要标题行，不要罗列规范）：第 1 段解读各高度湍流强度及 V=15 m/s、主导风向条件下的差异与工程含义；"
        "第 2 段解读层间切变指数及 ln v—ln z 拟合结论。定量须与 JSON 一致，写入正文时按系统提示的有效位数四舍五入，勿照抄长小数。\n\n"
        f"表2.5-2:\n{tbl252}\n\n表2.5-3:\n{tbl253}",
    )
    if t1:
        parts = split_paragraphs(t1)
        if len(parts) >= 2:
            bundle["sec252_interp"] = [parts[0]]
            bundle["sec253_interp"] = parts[1:] + shear_tail
        else:
            bundle["sec252_interp"] = parts
            bundle["sec253_interp"] = shear_tail

    hr = bundle.get("obs_heights_rose") or []
    hstr = "、".join(f"{int(h)} m" for h in hr) if hr else "（无具备风向的层次）"
    t2 = _try_chat(
        sys,
        "本节对应 2.6.1，已给出表 2.6-1 风向/风能频率节选及下列图件标题。"
        "请写 2～3 段中文说明（不要标题行，不要罗列规范）：概括主风向与主风能方向是否一致、随高度（"
        + hstr
        + "）如何变化；并简要说明各月玫瑰图反映的季节变化。可引用表 2.6-1 中占比最高的扇区名称，但不要编造表中未出现的数字；"
        "占比、角度等按系统提示的有效位数书写。\n\n"
        f"表2.6-1（节选）:\n{tbl261}\n\n图件:\n{caps261}",
    )
    if t2:
        bundle["sec261_after_figs"] = split_paragraphs(t2)

    t3 = _try_chat(
        sys,
        "对应 2.6.2、2.6.3。根据下列月平均表与日变化表（节选）各写 1 段中文分析（不要标题行，不要罗列规范），"
        "分别说明年内季节变化与日变化形态；定量描述须来自 JSON，呈现时按系统提示对风速等四舍五入，勿输出十余位小数。\n\n"
        f"表2.6-2:\n{tbl262v}\n\n表2.6-4（节选）:\n{tbl263}",
    )
    if t3:
        parts = split_paragraphs(t3)
        if len(parts) >= 2:
            bundle["sec262_after_figs"] = [parts[0]]
            bundle["sec263_after_figs"] = parts[1:]
        else:
            bundle["sec262_after_figs"] = parts

    t4 = _try_chat(
        sys,
        "对应 2.6.4、2.6.5。根据有效风速段表、风速/风能频率分布表（1～30 m/s 区间）及威布尔参数表，"
        "写 2 段中文分析（不要标题行，不要罗列规范）：第 1 段概括有效风速段与频率分布特征；第 2 段评述 k、A 及拟合图对资源评价的参考意义。"
        "定量须与 JSON 一致，正文中的小数位数按系统提示处理，勿逐字复制 JSON 中的长浮点串。\n\n"
        f"表2.6-5:\n{tbl264e}\n\n表2.6-6（节选）:\n{tbl264b}\n\n表2.6-7:\n{tbl265}",
    )
    if t4:
        parts = split_paragraphs(t4)
        if len(parts) >= 2:
            bundle["sec264_after_figs"] = [parts[0]]
            bundle["sec265_after_figs"] = parts[1:]
        else:
            bundle["sec264_after_figs"] = parts

    _fill_default_chart_commentaries(bundle)
