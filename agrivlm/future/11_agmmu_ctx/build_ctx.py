"""Paper 2, step 1 (cpuq, needs internet): build AgMMU-Ctx — per AgMMU MCQ question, its parsed context
(grower text, species, place, date) plus the environment before the question was asked:
county internal point (US Census 2023 Gazetteer; state = land-area-weighted mean of its counties when the
county is "None") and the 14 days of weather before the question date (Open-Meteo historical archive,
ERA5-based, hourly -> daily in local time).

  python future/11_agmmu_ctx/build_ctx.py            # -> ~/data/agmmu/agmmu_ctx.json (+ raw cache)

Idempotent: every API response is cached under ~/data/agmmu/ctx_cache/. Questions outside the US, or whose
place cannot be matched, get weather = null (a naturally missing modality, kept and reported).
"""
import csv
import datetime as dt
import io
import json
import re
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path("~/data/agmmu").expanduser()
CACHE = ROOT / "ctx_cache"
GAZ_URL = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2023_Gazetteer/2023_Gaz_counties_national.zip"
WX_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "precipitation", "soil_moisture_0_to_7cm"]
DAYS = 14
STATES = {"Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA", "Colorado": "CO",
          "Connecticut": "CT", "Delaware": "DE", "District of Columbia": "DC", "Florida": "FL", "Georgia": "GA",
          "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS",
          "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA",
          "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS", "Missouri": "MO", "Montana": "MT",
          "Nebraska": "NE", "Nevada": "NV", "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM",
          "New York": "NY", "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK",
          "Oregon": "OR", "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD",
          "Tennessee": "TN", "Texas": "TX", "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA",
          "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY", "Puerto Rico": "PR"}


def fetch(url: str, path: Path, tries: int = 5) -> bytes:
    if path.exists() and path.stat().st_size > 0:
        return path.read_bytes()
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "agrivlm-research/1.0"})
            data = urllib.request.urlopen(req, timeout=60).read()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp"); tmp.write_bytes(data); tmp.rename(path)
            time.sleep(0.5)                                   # stay far below the free-tier rate limit
            return data
        except Exception as e:                                # noqa: BLE001
            print(f"  retry {k + 1}/{tries} after {e}"); time.sleep(10 * (k + 1))
    raise RuntimeError(f"failed: {url}")


def parse_background(b: str) -> dict:
    get = lambda k: (m.group(1).strip() if (m := re.search(rf"^{k}: (.*)$", b, re.M)) else None)  # noqa: E731
    county, state = (get("location") or "None,None").split(",", 1)
    return {"grower_text": get("background info"), "species": get("species"), "county": county.strip(),
            "state": state.strip(), "time": get("time")}


def norm(name: str) -> str:
    return re.sub(r"[^a-z]", "", name.lower().replace("saint", "st").replace("st.", "st"))


def load_gazetteer() -> tuple[dict, dict]:
    raw = fetch(GAZ_URL, CACHE / "gaz_counties.zip")
    zf = zipfile.ZipFile(io.BytesIO(raw))
    txt = zf.read(zf.namelist()[0]).decode("latin-1")
    rows = list(csv.DictReader(io.StringIO(txt), delimiter="\t"))
    rows = [{k.strip(): v.strip() for k, v in r.items()} for r in rows]
    counties, acc = {}, {}
    for r in rows:
        lat, lon, area = float(r["INTPTLAT"]), float(r["INTPTLONG"]), float(r["ALAND"])
        counties[(r["USPS"], norm(r["NAME"]))] = (lat, lon)
        a = acc.setdefault(r["USPS"], [0.0, 0.0, 0.0]); a[0] += lat * area; a[1] += lon * area; a[2] += area
    states = {s: (a[0] / a[2], a[1] / a[2]) for s, a in acc.items()}
    return counties, states


def locate(ctx: dict, counties: dict, states: dict):
    st = STATES.get(ctx["state"])
    if st is None:
        return None, None, "outside_us_or_unknown"
    c = ctx["county"]
    if c and c != "None":
        for key in (norm(c), norm(c) + "county", norm(c.replace(" County", "")) + "parish", norm(c) + "city"):
            if (st, key) in counties:
                return *counties[(st, key)], "county"
    return *states[st], "state"


def daily_weather(lat: float, lon: float, day: dt.date) -> dict:
    start, end = day - dt.timedelta(days=DAYS), day - dt.timedelta(days=1)
    url = (f"{WX_URL}?latitude={lat:.4f}&longitude={lon:.4f}&start_date={start}&end_date={end}"
           f"&hourly={','.join(HOURLY)}&timezone=auto")
    j = json.loads(fetch(url, CACHE / "wx" / f"{lat:.4f}_{lon:.4f}_{start}_{end}.json"))
    h = {k: np.array([np.nan if v is None else v for v in j["hourly"][k]], float) for k in HOURLY}
    n = len(h["temperature_2m"]) // 24
    d = {k: v[: n * 24].reshape(n, 24) for k, v in h.items()}
    tmax, tmin = np.nanmax(d["temperature_2m"], 1), np.nanmin(d["temperature_2m"], 1)
    return {"start": str(start), "end": str(end),
            "tmax": tmax.round(1).tolist(), "tmin": tmin.round(1).tolist(),
            "precip": np.nansum(d["precipitation"], 1).round(1).tolist(),
            "rh_mean": np.nanmean(d["relative_humidity_2m"], 1).round(0).tolist(),
            "dewpoint_mean": np.nanmean(d["dew_point_2m"], 1).round(1).tolist(),
            "soil_moisture": np.nanmean(d["soil_moisture_0_to_7cm"], 1).round(3).tolist(),
            "humid_hours_rh90": int((h["relative_humidity_2m"] >= 90).sum()),
            "gdd_base10": float(np.clip((tmax + tmin) / 2 - 10, 0, None).sum().round(1))}


def weather_text(w: dict | None, ctx: dict) -> str | None:
    """Fixed template (decided before any model result)."""
    if w is None:
        return None
    place = f"{ctx['county']}, {ctx['state']}" if ctx["county"] not in (None, "None") else ctx["state"]
    rainy = sum(p >= 1.0 for p in w["precip"])
    return (f"Weather in {place} during the {DAYS} days before the question ({w['start']} to {w['end']}): "
            f"average daily high {np.mean(w['tmax']):.0f} C, average daily low {np.mean(w['tmin']):.0f} C, "
            f"total rainfall {sum(w['precip']):.0f} mm on {rainy} rainy days, average relative humidity "
            f"{np.mean(w['rh_mean']):.0f}%, {w['humid_hours_rh90']} hours with humidity of 90% or more, "
            f"topsoil moisture {np.mean(w['soil_moisture']):.2f} m3/m3, growing degree days (base 10 C) "
            f"{w['gdd_base10']:.0f}.")


def main() -> None:
    raw = json.loads((ROOT / "agmmu_e_filtered_hf1.json").read_text())
    counties, states = load_gazetteer()
    print(f"gazetteer: {len(counties)} counties, {len(states)} states")
    out, how = {}, Counter()
    for i, q in enumerate(raw):
        ctx = parse_background(q.get("question_background", ""))
        lat, lon, method = locate(ctx, counties, states)
        how[method] += 1
        w = None
        if lat is not None and ctx["time"]:
            w = daily_weather(lat, lon, dt.date.fromisoformat(ctx["time"][:10]))
        out[str(q["faq-id"])] = {**ctx, "lat": lat, "lon": lon, "geo": method, "weather": w,
                                 "weather_text": weather_text(w, ctx)}
        if i % 100 == 0:
            print(f"{i}/{len(raw)} {dict(how)}", flush=True)
    (ROOT / "agmmu_ctx.json").write_text(json.dumps(out, indent=1))
    n_w = sum(v["weather"] is not None for v in out.values())
    stats = {"questions": len(raw), "unique_faq": len(out), "geo": dict(how), "with_weather": n_w,
             "with_grower_text": sum(bool(v["grower_text"]) for v in out.values()),
             "with_species": sum(bool(v["species"]) for v in out.values()),
             "years": dict(Counter(v["time"][:4] for v in out.values() if v["time"]))}
    (ROOT / "agmmu_ctx_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    print("example:", next(v["weather_text"] for v in out.values() if v["weather_text"]))


if __name__ == "__main__":
    main()
