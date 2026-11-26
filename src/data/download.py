"""Download every public raw input into data/raw/.

Sources
- TEPCO Power Grid 需給実績 (area supply/demand actuals, incl. 太陽光発電実績)
- JEPX spot market summary (エリアプライス東京, 30 min)
- Open-Meteo Previous Runs API (forecast issued 48 h before valid time) + ERA5 archive

Nothing is ever synthesised: if a file cannot be fetched, the script stops with
instructions for a manual download (see README "Data").
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

import requests

from src.utils.config import load_config

UA = {"User-Agent": "Mozilla/5.0 (research demo; bf-solar-price-battery-demo)"}


def _get(url: str, retries: int = 3, **kw) -> requests.Response:
    last = None
    for i in range(retries):
        try:
            r = requests.get(url, headers=UA, timeout=60, **kw)
            if r.status_code == 200:
                return r
            last = f"HTTP {r.status_code}"
        except requests.RequestException as e:  # pragma: no cover - network
            last = str(e)
        time.sleep(2 * (i + 1))
    raise RuntimeError(f"GET failed {url}: {last}")


def _months(start: str, end: str):
    y, m = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    while (y, m) <= (ey, em):
        yield y, m
        m += 1
        if m == 13:
            y, m = y + 1, 1


def download_tepco(cfg: dict, raw: Path, force: bool = False) -> None:
    t = cfg["data"]["tepco"]
    out = raw / "tepco"
    out.mkdir(exist_ok=True)
    for fy in t["yearly_fys"]:
        f = out / f"area-{fy}.csv"
        if f.exists() and not force:
            continue
        f.write_bytes(_get(t["yearly_url"].format(fy=fy)).content)
        print("tepco", f.name)
    end = cfg["period"]["end"][:7]
    for y, m in _months(t["monthly_from"], end):
        yyyymm = f"{y}{m:02d}"
        f = out / f"eria_jukyu_{yyyymm}_03.csv"
        if f.exists() and not force:
            continue
        try:
            f.write_bytes(_get(t["monthly_url"].format(yyyymm=yyyymm)).content)
            print("tepco", f.name)
        except RuntimeError as e:
            raise SystemExit(
                f"{e}\nManual fallback: download {f.name} from "
                "https://www.tepco.co.jp/forecast/html/area_jukyu-j.html into data/raw/tepco/"
            )


def download_jepx(cfg: dict, raw: Path, force: bool = False) -> None:
    j = cfg["data"]["jepx"]
    out = raw / "jepx"
    out.mkdir(exist_ok=True)
    s = requests.Session()
    s.headers.update(UA)
    s.get(j["page"], timeout=60)  # session cookie
    for fy in j["fiscal_years"]:
        f = out / f"spot_summary_{fy}.csv"
        # the current fiscal year is always re-downloaded (it grows every day)
        if f.exists() and not force and fy < date.today().year - (date.today().month < 4):
            continue
        for attempt in range(3):
            r = s.post(j["download"], data={"dir": "spot_summary", "file": f"spot_summary_{fy}.csv"},
                       headers={"Referer": j["page"]}, timeout=120)
            if r.status_code == 200 and len(r.content) > 1000:
                f.write_bytes(r.content)
                print("jepx", f.name, len(r.content))
                break
            time.sleep(3)
        else:
            raise SystemExit(
                f"JEPX download failed for FY{fy}.\nManual fallback: on {j['page']} open "
                f"'スポット市場 > データダウンロード', choose 年度 {fy}, save as data/raw/jepx/{f.name}"
            )


def _weather_chunks(start: str, end: str):
    y0, y1 = int(start[:4]), int(end[:4])
    for y in range(y0, y1 + 1):
        a = max(start, f"{y}-01-01")
        b = min(end, f"{y}-12-31")
        yield a, b


def download_weather(cfg: dict, raw: Path, force: bool = False) -> None:
    w = cfg["data"]["weather"]
    out = raw / "weather"
    out.mkdir(exist_ok=True)
    names = list(w["points"])
    lats = ",".join(str(w["points"][n][0]) for n in names)
    lons = ",".join(str(w["points"][n][1]) for n in names)
    # start 2 days early so D-2 based lags exist on the first day
    start, end = cfg["period"]["start"], cfg["period"]["end"]
    lead = w["forecast_lead"]
    for kind in ("forecast", "archive"):
        for a, b in _weather_chunks(start, end):
            f = out / f"{kind}_{a}_{b}.json"
            if f.exists() and not force:
                continue
            if kind == "forecast":
                url = w["previous_runs_url"]
                hourly = ",".join(f"{v}_{lead}" for v in w["variables"])
            else:
                url = w["archive_url"]
                hourly = ",".join(w["variables"])
            params = dict(latitude=lats, longitude=lons, start_date=a, end_date=b,
                          hourly=hourly, timezone="Asia/Tokyo")
            data = _get(url, params=params).json()
            if isinstance(data, dict):
                data = [data]
            for name, d in zip(names, data):
                d["point"] = name
            f.write_text(json.dumps(data), encoding="utf-8")
            print("weather", f.name)
            time.sleep(1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config()
    raw = cfg["paths"]["raw"]
    download_tepco(cfg, raw, args.force)
    download_jepx(cfg, raw, args.force)
    download_weather(cfg, raw, args.force)
    print("download done")


if __name__ == "__main__":
    main()
