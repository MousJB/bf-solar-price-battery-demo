"""Parse raw files into tidy parquet tables (JST, naive timestamps = interval start)."""
from __future__ import annotations

import io
import json
from pathlib import Path

import polars as pl

from src.utils.config import load_config


def _decode(b: bytes) -> str:
    """TEPCO/JEPX files are cp932 or UTF-8 depending on the month."""
    for enc in ("utf-8-sig", "cp932"):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            pass
    return b.decode("cp932", errors="replace")


def _read_tepco_file(path: Path) -> pl.DataFrame:
    text = _decode(path.read_bytes())
    lines = text.splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("DATE"))
    header = lines[i].split(",")
    body_start = i + 1
    if lines[i + 1].startswith(",,"):  # two-row header (FY2023 yearly file)
        sub = lines[i + 1].split(",")
        header = [h or s for h, s in zip(header + [""] * (len(sub) - len(header)), sub)]
        body_start = i + 2
    scale = 10.0 if "万kWh" in "\n".join(lines[:i]) else 1.0  # 万kWh per hour -> MW average
    demand_col = next(h for h in header if "需要" in h)
    df = pl.read_csv(io.StringIO("\n".join([",".join(header)] + lines[body_start:])),
                     infer_schema_length=0)
    df = df.select(
        (pl.col("DATE") + " " + pl.col("TIME")).str.strptime(pl.Datetime, "%Y/%m/%d %H:%M").alias("ts"),
        (pl.col("太陽光発電実績").cast(pl.Float64) * scale).alias("solar_mw"),
        (pl.col(demand_col).cast(pl.Float64) * scale).alias("demand_mw"),
    )
    return df.drop_nulls("ts")


def load_tepco(raw: Path) -> pl.DataFrame:
    """Hourly TEPCO area solar + demand (MW average over the hour)."""
    frames = [_read_tepco_file(p) for p in sorted((raw / "tepco").glob("*.csv"))]
    df = pl.concat(frames)
    hourly = (df.with_columns(pl.col("ts").dt.truncate("1h"))
                .group_by("ts").agg(pl.col("solar_mw").mean(), pl.col("demand_mw").mean())
                .sort("ts"))
    return hourly


def load_jepx(raw: Path) -> pl.DataFrame:
    frames = []
    for p in sorted((raw / "jepx").glob("spot_summary_*.csv")):
        df = pl.read_csv(io.StringIO(_decode(p.read_bytes())), infer_schema_length=0)
        frames.append(df.select(
            pl.col("受渡日").str.strptime(pl.Date, "%Y/%m/%d").alias("date"),
            pl.col("時刻コード").cast(pl.Int32).alias("slot"),
            pl.col("エリアプライス東京(円/kWh)").cast(pl.Float64).alias("price"),
            pl.col("システムプライス(円/kWh)").cast(pl.Float64).alias("system_price"),
        ))
    df = pl.concat(frames).unique(["date", "slot"]).sort(["date", "slot"])
    # slot 1 = 00:00-00:30
    return df.with_columns(
        (pl.col("date").cast(pl.Datetime) + pl.duration(minutes=(pl.col("slot") - 1) * 30)).alias("ts")
    )


def load_weather(raw: Path, kind: str) -> pl.DataFrame:
    """Hourly weather averaged over the Kanto points (+ Tokyo point kept separately)."""
    rows = []
    for p in sorted((raw / "weather").glob(f"{kind}_*.json")):
        for d in json.loads(p.read_text(encoding="utf-8")):
            h = d["hourly"]
            df = pl.DataFrame(h).with_columns(
                pl.col("time").str.strptime(pl.Datetime, "%Y-%m-%dT%H:%M").alias("ts"),
                pl.lit(d["point"]).alias("point"),
            ).drop("time")
            df = df.rename({c: c.replace("_previous_day2", "") for c in df.columns})
            rows.append(df)
    df = pl.concat(rows)
    vars_ = [c for c in df.columns if c not in ("ts", "point")]
    df = df.with_columns([pl.col(v).cast(pl.Float64) for v in vars_])
    mean = df.group_by("ts").agg([pl.col(v).mean().alias(f"w_{v}") for v in vars_])
    tokyo = df.filter(pl.col("point") == "tokyo").select(
        "ts", *[pl.col(v).alias(f"w_tokyo_{v}") for v in ("shortwave_radiation", "temperature_2m")])
    # spread of irradiance across points = spatial uncertainty proxy
    spread = df.group_by("ts").agg(pl.col("shortwave_radiation").std().alias("w_ghi_spread"))
    return mean.join(tokyo, on="ts").join(spread, on="ts").sort("ts")


def main():
    cfg = load_config()
    raw, out = cfg["paths"]["raw"], cfg["paths"]["processed"]
    solar = load_tepco(raw)
    price = load_jepx(raw)
    wfc = load_weather(raw, "forecast")
    wobs = load_weather(raw, "archive")
    start, end = pl.lit(cfg["period"]["start"]).str.to_date(), pl.lit(cfg["period"]["end"]).str.to_date()
    solar = solar.filter(pl.col("ts").dt.date().is_between(start, end))
    price = price.filter(pl.col("date").is_between(start, end))
    solar.write_parquet(out / "solar_hourly.parquet")
    price.write_parquet(out / "price_30min.parquet")
    wfc.write_parquet(out / "weather_forecast.parquet")
    wobs.write_parquet(out / "weather_observed.parquet")
    print(f"solar {solar.shape} {solar['ts'].min()} -> {solar['ts'].max()}")
    print(f"price {price.shape} {price['ts'].min()} -> {price['ts'].max()}")
    print(f"weather fc {wfc.shape}, obs {wobs.shape}")


if __name__ == "__main__":
    main()
