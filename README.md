# WIND_AGENT：风能资源章节撰写 Demo

验证「测风数据 → 分析制图 → 大模型撰写说明性文字 → Word 排版」的可行性，对应可研报告 **第 2 章** 中的 **2.4～2.6**（测风塔及资料分析、风况分析、风能资源分析）。

## 环境

- Python 3.10+
- 工程根目录放置测风 Excel：`EEE2104测风塔数据（2022-2023）.xlsx`（列：`data_time, speed, direction, temperature, humidity, pressure, layer`，`layer` 为米制高度）

## 安装与运行

```powershell
cd D:\DONTSTOP\WIND_AGENT
pip install -r requirements.txt
copy .env.example .env
```

在 `.env` 中填写（**勿将密钥提交到 git**）：

```
OPENAI_API_KEY=你的密钥
OPENAI_BASE_URL=https://xh.v1api.cc/v1
OPENAI_MODEL=gpt-5
OPENAI_TIMEOUT=120
```

`OPENAI_TIMEOUT` 为单次 API 请求总超时秒数（默认 120）；经代理或模型较慢时若仍报 `APITimeoutError` 可适当调大。

生成 Word 与图表：

```powershell
python -m wind_report_demo.run_pipeline
```

输出目录：`output/{年}_{月}_{日}_{时}_{分}/`（本地时间，单层子文件夹，段内为零填充数字），该文件夹内一次包含全部产物：

- `风能资源测风分析_Demo_2.4-2.6.docx`：编制依据、2.4～2.6 正文（大模型生成）、统计表与插图
- `analysis_summary.json`：结构化成果摘要
- 若干 `*.png`：风向/风能玫瑰图、月变化、日变化、威布尔拟合、风切变剖面等（与 Word 同目录）

未配置 `OPENAI_API_KEY` 或 LLM 调用失败时，程序**会报错退出**。同一自然分钟内再次运行会**覆盖**同名的 `output/{年}_{月}_{日}_{时}_{分}/` 目录。

## 模块说明

| 模块 | 作用 |
|------|------|
| `wind_report_demo/data_loader.py` | 读取长表 Excel 并展宽为各高度列 |
| `wind_report_demo/qc_analysis.py` | 依据 GB/T 18710、NB/T 31147 的简化合理性检验与完整率 |
| `wind_report_demo/wind_calculations.py` | 湿空气密度、切变指数矩阵、湍流（小时工程近似）、层间检验、缺测时段合并等 |
| `wind_report_demo/metrics.py` | 月/日统计、威布尔拟合、风向频率表、分速段频率等 |
| `wind_report_demo/plotting.py` | Matplotlib 出图（强制 `Agg` 后端，适合无界面服务器） |
| `wind_report_demo/llm_narrative.py` | OpenAI 兼容接口（短超时、少重试）；正文主体由程序按示例可研结构撰写 |
| `wind_report_demo/build_word.py` | `python-docx`：宋体小四、黑色、非加粗，表图居中排版 |
| `wind_report_demo/run_pipeline.py` | 一键流水线 |

分析时段默认取 **2022 年全年**（与示例可研中「摘出完整日历年」做法一致）。

## 合规说明

示例可研 PDF 著作权归编制单位所有；本 Demo 仅借鉴**章节结构与写作范式**，定量结论均来自你方提供的 `EEE2104` 测风数据。
