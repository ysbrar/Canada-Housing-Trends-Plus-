from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import requests

# ── URLs ───────────────────────────────────────────────────────────────────────
STATCAN_NHPI_ZIP  = "https://www150.statcan.gc.ca/n1/tbl/csv/18100205-eng.zip"
STATCAN_CPI_ZIP   = "https://www150.statcan.gc.ca/n1/tbl/csv/18100004-eng.zip"
BOC_OVERNIGHT_CSV = "https://www.bankofcanada.ca/valet/observations/V39079/csv?start_date=2010-01-01"

# ── Geographies: UI label → exact StatCan GEO column value ────────────────────
GEO_CHOICES: Dict[str, str] = {
    "Canada":             "Canada",
    "Toronto":            "Toronto, Ontario",
    "Vancouver":          "Vancouver, British Columbia",
    "Calgary":            "Calgary, Alberta",
    "Edmonton":           "Edmonton, Alberta",
    "Ottawa–Gatineau":    "Ottawa-Gatineau, Ontario part, Ontario/Quebec",
    "Montréal":           "Montréal, Quebec",
    "Winnipeg":           "Winnipeg, Manitoba",
    "Halifax":            "Halifax, Nova Scotia",
    "Hamilton":           "Hamilton, Ontario",
    "Saskatoon":          "Saskatoon, Saskatchewan",
    "Regina":             "Regina, Saskatchewan",
    "Victoria":           "Victoria, British Columbia",
    "Québec City":        "Québec, Quebec",
    "London":             "London, Ontario",
    "Kitchener-Waterloo": "Kitchener-Cambridge-Waterloo, Ontario",
    "Oshawa":             "Oshawa, Ontario",
}

GEO_REVERSE = {v: k for k, v in GEO_CHOICES.items()}


# ── Helpers ────────────────────────────────────────────────────────────────────
def ensure_dirs(project_root: Path) -> Dict[str, Path]:
    dirs = {
        "raw":    project_root / "data" / "raw",
        "output": project_root / "output",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def _download(url: str, dest: Path) -> Path:
    if not dest.exists():
        r = requests.get(url, timeout=90)
        r.raise_for_status()
        dest.write_bytes(r.content)
    return dest


def _unzip_csv(zip_path: Path, raw_dir: Path) -> Path:
    with zipfile.ZipFile(zip_path) as z:
        csv_name = next(n for n in z.namelist() if n.endswith(".csv"))
        target = raw_dir / Path(csv_name).name
        if not target.exists():
            target.write_bytes(z.read(csv_name))
    return target


def _col(columns, needle: str) -> Optional[str]:
    return next((c for c in columns if needle.lower() in c.lower()), None)


# ── Loaders ────────────────────────────────────────────────────────────────────
def load_nhpi(project_root: Path) -> pd.DataFrame:
    dirs = ensure_dirs(project_root)
    raw_csv = dirs["raw"] / "18100205.csv"

    if not raw_csv.exists():
        zip_path = _download(STATCAN_NHPI_ZIP, dirs["raw"] / "18100205-eng.zip")
        raw_csv  = _unzip_csv(zip_path, dirs["raw"])

    df = pd.read_csv(raw_csv, low_memory=False)
    df = df[df["GEO"].isin(GEO_CHOICES.values())].copy()

    struct_col = _col(df.columns, "New housing price indexes")
    if struct_col:
        df = df[df[struct_col] == "Total (house and land)"].copy()

    df["date"]       = pd.to_datetime(df["REF_DATE"], errors="coerce")
    df["nhpi_index"] = pd.to_numeric(df["VALUE"], errors="coerce")
    df = df.dropna(subset=["date", "nhpi_index"])
    df["GEO"] = df["GEO"].map(GEO_REVERSE)

    return (
        df.groupby(["GEO", "date"], as_index=False)["nhpi_index"].mean()
        .query("date >= '2010-01-01'")
        .sort_values(["GEO", "date"])
        .reset_index(drop=True)
    )


def load_cpi(project_root: Path) -> pd.DataFrame:
    dirs = ensure_dirs(project_root)
    raw_csv = dirs["raw"] / "18100004.csv"

    if not raw_csv.exists():
        zip_path = _download(STATCAN_CPI_ZIP, dirs["raw"] / "18100004-eng.zip")
        raw_csv  = _unzip_csv(zip_path, dirs["raw"])

    df = pd.read_csv(raw_csv, low_memory=False)
    df = df[df["GEO"] == "Canada"].copy()

    basket_col = _col(df.columns, "Products and product groups")
    if basket_col:
        df = df[df[basket_col].str.lower() == "all-items"].copy()

    df["date"]          = pd.to_datetime(df["REF_DATE"], errors="coerce")
    df["cpi_index_raw"] = pd.to_numeric(df["VALUE"], errors="coerce")
    df = df.dropna(subset=["date", "cpi_index_raw"]).query("date >= '2010-01-01'").sort_values("date")

    base = df.loc[df["date"] == "2016-01-01", "cpi_index_raw"]
    base_val = float(base.iloc[0]) if not base.empty else float(df["cpi_index_raw"].iloc[0])
    df["cpi_index"] = df["cpi_index_raw"] / base_val * 100
    return df[["date", "cpi_index"]].reset_index(drop=True)


def load_policy_rate(project_root: Path) -> pd.DataFrame:
    dirs = ensure_dirs(project_root)
    csv_path = dirs["raw"] / "boc_v39079.csv"

    try:
        _download(BOC_OVERNIGHT_CSV, csv_path)
    except Exception:
        return pd.DataFrame(columns=["date", "policy_rate"])

    lines = csv_path.read_text(encoding="utf-8").splitlines()
    header = next((i for i, l in enumerate(lines[:60]) if l.lower().startswith("date,")), None)
    if header is None:
        return pd.DataFrame(columns=["date", "policy_rate"])

    df = pd.read_csv(io.StringIO("\n".join(lines[header:])))
    rate_col = next((c for c in df.columns if "v39079" in c.lower()), None)
    if rate_col is None:
        return pd.DataFrame(columns=["date", "policy_rate"])

    df["date"]        = pd.to_datetime(df["date"], errors="coerce")
    df["policy_rate"] = pd.to_numeric(df[rate_col], errors="coerce")
    return (
        df.dropna(subset=["date", "policy_rate"])
        .query("date >= '2010-01-01'")
        .set_index("date").resample("MS").ffill().reset_index()
        [["date", "policy_rate"]]
    )


# ── Feature engineering ────────────────────────────────────────────────────────
def feature_engineer(nhpi: pd.DataFrame) -> pd.DataFrame:
    def _per_geo(g):
        g = g.set_index("date").asfreq("MS")
        g["nhpi_ma12"] = g["nhpi_index"].rolling(12, min_periods=1).mean()
        g["nhpi_yoy"]  = g["nhpi_index"].pct_change(12) * 100
        g["nhpi_mom"]  = g["nhpi_index"].pct_change(1)  * 100
        return g.reset_index()

    return (
        nhpi.groupby("GEO", group_keys=False)
        .apply(_per_geo)
        .sort_values(["GEO", "date"])
        .reset_index(drop=True)
    )


# ── Entry point ────────────────────────────────────────────────────────────────
def build_all(project_root: Path) -> pd.DataFrame:
    nhpi = feature_engineer(load_nhpi(project_root))

    try:
        cpi = load_cpi(project_root)
    except Exception:
        cpi = pd.DataFrame(columns=["date", "cpi_index"])

    try:
        rate = load_policy_rate(project_root)
    except Exception:
        rate = pd.DataFrame(columns=["date", "policy_rate"])

    return nhpi.merge(cpi, on="date", how="left").merge(rate, on="date", how="left")
