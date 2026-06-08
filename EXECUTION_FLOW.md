# WIND_AGENT 执行流程图

```mermaid
flowchart TD
    A[启动入口\npython -m wind_report_demo.run_pipeline] --> B[run_all]
    B --> C[创建输出目录\noutput/YYYY_MM_DD_HH_MM]
    C --> D[find_mast_excel\n自动查找测风塔 Excel]
    D --> E[load_mast_long\n读取长表原始数据]
    E --> F[按时间窗口截取\n2022-01-01 ~ 2022-12-31]
    F --> G[long_to_wide\n转换为多高度宽表]
    G --> H[infer_observation_capabilities\n识别可用高度/观测要素]
    H --> I[drop_invalid\n剔除无效风速风向]

    I --> J[生成基础统计 stats_core\n塔号/周期/各高度平均风速/观测信息]
    J --> K[generate_narratives\n调用 LLM 生成 2.4/2.5/2.6 初稿]
    K --> L[split_paragraphs\n拆分段落]
    L --> M[_build_bundle\n汇总全报告所需表格/图/文字]

    M --> N1[QC 与数据检查]
    M --> N2[风况与风资源计算]
    M --> N3[图表生成]
    M --> N4[报告章节素材组装]

    N1 --> O1[完整率/缺测区间/QC 标记\n相邻时次跳变/层间校验]
    N2 --> O2[空气密度/风功率密度\n湍流/风切变/Weibull\n月变化/日变化/风玫瑰]
    N3 --> O3[生成 PNG\n风玫瑰图/月玫瑰图\n月变化/日变化/频率图\nWeibull/风切变剖面]
    N4 --> O4[生成 DataFrame 与章节文本\n2.4 / 2.5 / 2.6]

    O1 --> P[形成 bundle]
    O2 --> P
    O3 --> P
    O4 --> P

    P --> Q[enrich_report_bundle\nLLM 补写图表后的分析文字]
    Q --> R[build_document\npython-docx 排版 Word]
    R --> S[输出 DOCX]
    S --> T[docx_to_pdf\nWindows Word COM 转 PDF]
    S --> U[写 analysis_summary.json]
    T --> V[输出 PDF]
    U --> W[输出 JSON]
    V --> X[最终产物目录]
    W --> X
    O3 --> X
```

## 一句话理解

这个项目的主线就是：

`测风塔 Excel -> 数据清洗/QC -> 风资源统计计算 -> 图表生成 -> LLM 写分析文字 -> Word 排版 -> PDF/JSON 输出`

