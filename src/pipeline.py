"""
pipeline.py — Data loading, cleaning, and feature engineering
for the Canada Housing Price Trends dashboard.

Key fixes vs. original:
 • Correct structure type filter: "Total (house and land)" (not "House and land")
 • Exact GEO matching using real StatCan column values
 • 17 geographies supported (Canada + 16 cities/CMAs)
 • Local CSV fallback: drop 18100205.csv / 18100004.csv / boc_v39079.csv into
   data/raw/ and the loaders will use them instead of hitting the network.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import requests

# ── Remote URLs ────────────────────────────────────────────────────────────────
STATCAN_NHPI_ZIP    = "https://www150.statcan.gc.ca/n1/tbl/csv/18100205-eng.zip"
STATCAN_CPI_ZIP     = "https://www150.statcan.gc.ca/n1/tbl/csv/18100004-eng.zip"
BOC_OVERNIGHT_CSV   = (
    "https://www.bankofcanada.ca/valet/observations/V39079/csv?start_date=2010-01-01"
)

# ── Geography choices ──────────────────────────────────────────────────────────
# Keys   = labels shown in the Streamlit UI
# Values = exact strings from the StatCan GEO column in 18100205-eng.csv
GEO_CHOICES: Dict[str, str] = {
    "Canada":              "Canada",
    "Toronto":             "Toronto, Ontario",
    "Vancouver":           "Vancouver, British Columbia",
    "Calgary":             "Calgary, Alberta",
    "Edmonton":            "Edmonton, Alberta",
    "Ottawa–Gatineau":     "Ottawa-Gatineau, Ontario part, Ontario/Quebec",
    "Montréal":            "Montréal, Quebec",
    "Winnipeg":            "Winnipeg, Manitoba",
    "Halifax":             "Halifax, Nova Scotia",
    "Hamilton":            "Hamilton, Ontario",
    "Saskatoon":           "Saskatoon, Saskatchewan",
    "Regina":              "Regina, Saskatchewan",
    "Victoria":            "Victoria, British Columbia",
    "Québec City":         "Québec, Quebec",
    "London":              "London, Ontario",
    "Kitchener-Waterloo":  "Kitchener-Cambridge-Waterloo, Ontario",
    "Oshawa":              "Oshawa, Ontario",
}

# Display name → StatCan GEO value (reversed for easy lookup)
GEO_REVERSE: Dict[str, str] = {v: k for k, v in GEO_CHOICES.items()}

# Preferred structure type, tried in order
_STRUCT_PRIORITY = [
    "Total (house and land)",
    "House only",
    "Total",
]

# ── Filesystem helpers ─────────────────────────────────────────────────────────

def ensure_dirs(project_root: Path) -> Dict[str, Path]:
    dirs = {
        "data":      project_root / "data",
        "raw":       project_root / "data" / "raw",
        "processed": project_root / "data" / "processed",
        "output":    project_root / "output",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def _download_if_missing(url: str, dest: Path) -> Path:
    """Download *url* into *dest* unless the file already exists."""
    if not dest.exists():
        r = requests.get(url, timeout=90)
        r.raise_for_status()
        dest.write_bytes(r.content)
    return dest


def _extract_csv_from_zip(zip_path: Path, raw_dir: Path) -> Path:
    with zipfile.ZipFile(zip_path, "r") as z:
        csv_names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise FileNotFoundError(f"No CSV found inside {zip_path.name}")
        target = raw_dir / Path(csv_names[0]).name
        if not target.exists():
            with z.open(csv_names[0]) as f_in, open(target, "wb") as f_out:
                f_out.write(f_in.read())
    return target


def _col_like(columns, needle: str) -> Optional[str]:
    """Return the first column name that contains *needle* (case-insensitive)."""
    needle_l = needle.lower()
    for c in columns:
        if needle_l in str(c).lower():
            return c
    return None


# ── NHPI loader ────────────────────────────────────────────────────────────────

def load_nhpi(project_root: Path) -> pd.DataFrame:
    """
    Load the StatCan NHPI table (18100205) and return a long-form DataFrame
    with columns: [date, GEO, nhpi_index].

    GEO values use the display names from GEO_CHOICES (e.g. "Toronto").
    Only "Total (house and land)" rows are kept.
    """
    dirs = ensure_dirs(project_root)
    raw_csv = dirs["raw"] / "18100205.csv"

    # ── Resolve CSV path ─────────────────────────────────────────────────
    if not raw_csv.exists():
        try:
            zip_path = _download_if_missing(
                STATCAN_NHPI_ZIP, dirs["raw"] / "18100205-eng.zip"
            )
            raw_csv = _extract_csv_from_zip(zip_path, dirs["raw"])
        except Exception as exc:
            raise RuntimeError(
                f"Could not obtain NHPI data. Place 18100205.csv in {dirs['raw']} "
                f"or check your internet connection.\nOriginal error: {exc}"
            )

    df = pd.read_csv(raw_csv, low_memory=False)

    # ── Column validation ────────────────────────────────────────────────
    required = {"REF_DATE", "GEO", "VALUE"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Unexpected NHPI schema — missing columns: {missing}")

    # ── Filter to our geographies ────────────────────────────────────────
    wanted_geos = set(GEO_CHOICES.values())
    df = df[df["GEO"].isin(wanted_geos)].copy()
    if df.empty:
        raise ValueError("No matching geographies found in NHPI data.")

    # ── Keep only the best available structure type ──────────────────────
    struct_col = _col_like(df.columns, "New housing price indexes")
    if struct_col is None:
        struct_col = _col_like(df.columns, "Structure type")

    if struct_col:
        for preferred in _STRUCT_PRIORITY:
            subset = df[df[struct_col] == preferred]
            if not subset.empty:
                df = subset.copy()
                break
        # If none matched, keep all and let the groupby deduplicate by mean

    # ── Parse date and value ─────────────────────────────────────────────
    df["date"]       = pd.to_datetime(df["REF_DATE"], errors="coerce")
    df["nhpi_index"] = pd.to_numeric(df["VALUE"],    errors="coerce")
    df = df.dropna(subset=["date", "nhpi_index"])

    # ── Rename GEO to display labels ─────────────────────────────────────
    df["GEO"] = df["GEO"].map(GEO_REVERSE).fillna(df["GEO"])

    # ── Deduplicate (in case multiple rows remain) and trim to 2010+ ──────
    df = (
        df.groupby(["GEO", "date"], as_index=False)["nhpi_index"]
        .mean()
        .query("date >= '2010-01-01'")
        .sort_values(["GEO", "date"])
        .reset_index(drop=True)
    )
    return df


# ── CPI loader ─────────────────────────────────────────────────────────────────

def load_cpi(project_root: Path) -> pd.DataFrame:
    """
    Load StatCan CPI (18100004) for Canada — All-items.
    Returns [date, cpi_index] normalised to 100 at 2016-01.
    """
    dirs = ensure_dirs(project_root)
    raw_csv = dirs["raw"] / "18100004.csv"

    if not raw_csv.exists():
        try:
            zip_path = _download_if_missing(
                STATCAN_CPI_ZIP, dirs["raw"] / "18100004-eng.zip"
            )
            raw_csv = _extract_csv_from_zip(zip_path, dirs["raw"])
        except Exception as exc:
            raise RuntimeError(
                f"Could not obtain CPI data.\nOriginal error: {exc}"
            )

    df = pd.read_csv(raw_csv, low_memory=False)

    # Canada only + All-items basket
    cpi = df[df["GEO"] == "Canada"].copy()
    basket_col = _col_like(cpi.columns, "Products and product groups")
    if basket_col:
        mask = cpi[basket_col].astype(str).str.lower() == "all-items"
        if mask.any():
            cpi = cpi[mask].copy()

    cpi["date"]          = pd.to_datetime(cpi["REF_DATE"], errors="coerce")
    cpi["cpi_index_raw"] = pd.to_numeric(cpi["VALUE"],    errors="coerce")
    cpi = cpi.dropna(subset=["date", "cpi_index_raw"]).sort_values("date")
    cpi = cpi[cpi["date"] >= "2010-01-01"].copy()

    # Normalise to 2016-01 = 100
    base_ts = pd.Timestamp("2016-01-01")
    base_row = cpi[cpi["date"] == base_ts]
    base_val = float(base_row["cpi_index_raw"].iloc[0]) if not base_row.empty else float(cpi["cpi_index_raw"].iloc[0])
    cpi["cpi_index"] = cpi["cpi_index_raw"] / base_val * 100.0
    return cpi[["date", "cpi_index"]].reset_index(drop=True)


# ── Bank of Canada overnight rate loader ───────────────────────────────────────

def load_policy_rate(project_root: Path) -> pd.DataFrame:
    """
    Load BoC target overnight rate (V39079).
    Returns [date, policy_rate] at monthly frequency (forward-filled).
    """
    dirs = ensure_dirs(project_root)
    csv_path = dirs["raw"] / "boc_v39079.csv"

    if not csv_path.exists():
        try:
            _download_if_missing(BOC_OVERNIGHT_CSV, csv_path)
        except Exception:
            return pd.DataFrame(columns=["date", "policy_rate"])

    raw = csv_path.read_text(encoding="utf-8")
    lines = raw.splitlines()

    # Locate the data header row (starts with "date,")
    header_idx = next(
        (i for i, line in enumerate(lines[:60]) if line.lower().startswith("date,")),
        None,
    )
    if header_idx is None:
        return pd.DataFrame(columns=["date", "policy_rate"])

    df = pd.read_csv(io.StringIO("\n".join(lines[header_idx:])))
    if "date" not in df.columns and "Date" in df.columns:
        df = df.rename(columns={"Date": "date"})

    rate_col = next(
        (c for c in df.columns if "v39079" in c.lower()),
        None,
    )
    if rate_col is None:
        return pd.DataFrame(columns=["date", "policy_rate"])

    df["date"]        = pd.to_datetime(df["date"], errors="coerce")
    df["policy_rate"] = pd.to_numeric(df[rate_col], errors="coerce")
    df = (
        df.dropna(subset=["date", "policy_rate"])
        .query("date >= '2010-01-01'")
        .set_index("date")
        .resample("MS")
        .ffill()
        .reset_index()
    )
    return df[["date", "policy_rate"]]


# ── Feature engineering ────────────────────────────────────────────────────────

def feature_engineer(nhpi: pd.DataFrame) -> pd.DataFrame:
    """
    Per-geography:
      • nhpi_ma12   — 12-month rolling average
      • nhpi_yoy    — year-over-year % change
      • nhpi_mom    — month-over-month % change
      • nhpi_norm   — normalised to 100 at 2010-01 (for cross-city comparison)
    """
    def _per_geo(g: pd.DataFrame) -> pd.DataFrame:
        g = g.set_index("date").asfreq("MS")
        g["nhpi_ma12"] = g["nhpi_index"].rolling(12, min_periods=1).mean()
        g["nhpi_yoy"]  = g["nhpi_index"].pct_change(12) * 100
        g["nhpi_mom"]  = g["nhpi_index"].pct_change(1)  * 100

        base_val = g.loc[g.index >= "2010-01-01", "nhpi_index"].iloc[0] if not g.empty else np.nan
        g["nhpi_norm"] = g["nhpi_index"] / base_val * 100 if base_val else np.nan
        return g.reset_index()

    return (
        nhpi.groupby("GEO", group_keys=False)
        .apply(_per_geo)
        .sort_values(["GEO", "date"])
        .reset_index(drop=True)
    )


def merge_macro(
    nhpi_feat: pd.DataFrame,
    cpi: pd.DataFrame,
    rate: pd.DataFrame,
) -> pd.DataFrame:
    df = nhpi_feat.merge(cpi,  on="date", how="left")
    df = df.merge(rate, on="date", how="left")
    return df


# ── Top-level convenience ──────────────────────────────────────────────────────

def build_all(project_root: Path) -> pd.DataFrame:
    """Load everything, engineer features, merge, return a single DataFrame."""
    nhpi      = load_nhpi(project_root)
    nhpi_feat = feature_engineer(nhpi)

    try:
        cpi = load_cpi(project_root)
    except Exception as exc:
        print(f"[pipeline] CPI load failed: {exc}")
        cpi = pd.DataFrame(columns=["date", "cpi_index"])

    try:
        rate = load_policy_rate(project_root)
    except Exception as exc:
        print(f"[pipeline] Policy rate load failed: {exc}")
        rate = pd.DataFrame(columns=["date", "policy_rate"])

    return merge_macro(nhpi_feat, cpi, rate)
