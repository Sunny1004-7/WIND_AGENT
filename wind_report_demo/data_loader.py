from __future__ import annotations

import pandas as pd


def load_mast_long(path) -> pd.DataFrame:
    df = pd.read_excel(path)
    df.columns = [c.strip().lower() for c in df.columns]
    need = {"data_time", "speed", "direction", "temperature", "humidity", "pressure", "layer"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"Excel 缺少列: {missing}")
    df["data_time"] = pd.to_datetime(df["data_time"])
    for c in ("speed", "direction", "temperature", "humidity", "pressure"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["layer"] = pd.to_numeric(df["layer"], errors="coerce").astype("Int64")
    return df.sort_values(["data_time", "layer"]).reset_index(drop=True)


def long_to_wide(df: pd.DataFrame) -> pd.DataFrame:
    """每行一个时刻，列 speed_10, direction_10, ... 以及气象（取 10m 层记录）。"""
    met = (
        df.loc[df["layer"] == 10, ["data_time", "temperature", "humidity", "pressure"]]
        .drop_duplicates("data_time")
        .rename(
            columns={
                "temperature": "temperature_10",
                "humidity": "humidity_10",
                "pressure": "pressure_kpa",
            }
        )
    )
    piv = df.pivot_table(index="data_time", columns="layer", values=["speed", "direction"], aggfunc="first")
    piv.columns = [f"{a}_{int(b)}m" for a, b in piv.columns]
    wide = met.merge(piv, on="data_time", how="right")
    return wide.sort_values("data_time").reset_index(drop=True)


def filter_analysis_window(wide: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    s = pd.Timestamp(start)
    e = pd.Timestamp(end)
    m = (wide["data_time"] >= s) & (wide["data_time"] <= e)
    return wide.loc[m].copy()
