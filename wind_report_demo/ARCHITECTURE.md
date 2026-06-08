wind_report_demo

{
    run_pipeline.py      总编排入口 run_all：定时段、调各模块、组 bundle、写 Word/PDF/JSON。

    config.py            工程根路径、查找测风 Excel、LLM 接口与超时、编制依据摘录文本。

    data_loader.py       读 xlsx 为长表、透视为宽表（多高度风速/风向 + 10 m 气象列）。

    mast_observation.py  判定各层风速/风向是否有效、表 2.4-1 观测要素文案、缺测参与层、主导扇区角。

    qc_analysis.py       剔除越界与缺测组合、完整率、连续不变小时等 QC 统计。

    wind_calculations.py 湿空气密度、风功率密度、湍流小时序列、切变矩阵与 ln–ln 回归、NB 层间检验、多层同时缺测时段等。

    metrics.py           月/日平均风速与风功率、威布尔拟合、风玫瑰统计量、多高度风速–风能分箱宽表。

    plotting.py          matplotlib 出图：年/月玫瑰、月日变化、频率直方图、威布尔曲线、切变剖面等 PNG。

    llm_narrative.py     调用大模型写 2.4/2.5/2.6 开篇与表图后分析段落。

    build_word.py        按 bundle 排版 Word：节标题、正文缩进、表、图、威布尔公式行等。

    docx_to_pdf.py       Windows 下用 Word COM 将本次 docx 另存为同名 pdf（不可用时跳过）。
}

