# 🇨🇦 Canada Housing Trends Dashboard

An interactive dashboard analysing Canada's **New Housing Price Index (NHPI)** using official Statistics Canada data (2010–present), now covering **17 geographies** including all major cities.

Built with **Python, Pandas, Plotly, Streamlit, and Statsmodels**.

Live Demo: https://ysbrar-canada-housing-trends-plus--srcapp-v9vpp9.streamlit.app

---

## 📊 Features

### Tab 1 — NHPI Trends
- Line chart of monthly NHPI for up to 17 cities/regions simultaneously
- Optional 12-month moving average overlay
- Key event annotations: Ontario Fair Housing Plan (2017), mortgage stress test (2018), COVID onset (2020), BoC rate hike cycle (2022)
- YoY % bar chart (green = growth, red = decline)

### Tab 2 — City Comparison
- **Normalised growth chart** — all cities rebased to 100 at the start of your date range, making cumulative growth directly comparable across markets
- **YoY heatmap** — cities × years grid with diverging colour scale
- **Price level summary table** — latest NHPI, peak, YoY %, and total change since filter start

### Tab 3 — Forecast
- **SARIMA** with automatic order selection (AIC grid search over 7 candidate orders)
- **Holt-Winters ETS** with automatic additive/multiplicative seasonality selection
- **12-month back-test** (holdout RMSE) to recommend the better-fitting model
- Side-by-side model comparison option
- Downloadable forecast table

### Tab 4 — Macro Context
- CPI vs NHPI overlay (both on 2016 = 100 base)
- Bank of Canada overnight rate time series
- Scatter plot: policy rate vs NHPI YoY % with OLS trendline

### Tab 5 — Data & Export
- Full filtered dataset view
- Download filtered CSV
- Download plain-text insights summary

---

## 🌆 Supported Geographies (17)

| Display name       | StatCan GEO label                              |
|--------------------|------------------------------------------------|
| Canada             | Canada                                         |
| Toronto            | Toronto, Ontario                               |
| Vancouver          | Vancouver, British Columbia                    |
| Calgary            | Calgary, Alberta                               |
| Edmonton           | Edmonton, Alberta                              |
| Ottawa–Gatineau    | Ottawa-Gatineau, Ontario part, Ontario/Quebec  |
| Montréal           | Montréal, Quebec                               |
| Winnipeg           | Winnipeg, Manitoba                             |
| Halifax            | Halifax, Nova Scotia                           |
| Hamilton           | Hamilton, Ontario                              |
| Saskatoon          | Saskatoon, Saskatchewan                        |
| Regina             | Regina, Saskatchewan                           |
| Victoria           | Victoria, British Columbia                     |
| Québec City        | Québec, Quebec                                 |
| London             | London, Ontario                                |
| Kitchener-Waterloo | Kitchener-Cambridge-Waterloo, Ontario          |
| Oshawa             | Oshawa, Ontario                                |

---

## 🛠 Setup

```bash
git clone <your-repo-url>
cd canada_housing_trends_plus

python3 -m venv .venv
source .venv/bin/activate          # macOS / Linux
.venv\Scripts\activate             # Windows

pip install -r requirements.txt
streamlit run src/app.py
# or: .venv/bin/streamlit run src/app.py
```

### Offline / manual data
If you have no internet access, place these files in `data/raw/` and the app will use them directly:
- `18100205.csv` — StatCan NHPI table
- `18100004.csv` — StatCan CPI table
- `boc_v39079.csv` — Bank of Canada overnight rate

---

## 🐛 Bugs fixed vs. original
| # | Issue | Fix |
|---|-------|-----|
| 1 | Structure type filter checked for `"House and land"` — a value that does not exist in the data | Changed to `"Total (house and land)"` |
| 2 | `GEO_CHOICES` only contained `"Canada"` — all city selections silently returned no data | Added 16 cities with exact StatCan GEO labels |
| 3 | `str.match()` regex used for GEO matching — unreliable for strings with commas and accents | Changed to `isin()` with exact values |
| 4 | SARIMA used fixed `(1,1,1)(1,1,1,12)` order regardless of data | AIC-based grid search across 7 candidate orders |
| 5 | No model evaluation / comparison | Added Holt-Winters ETS + 12-month holdout back-test |

---

## 🚀 Tech Stack
- **Python 3.12+**
- `pandas` · `numpy` · `requests`
- `statsmodels` (SARIMAX, ExponentialSmoothing)
- `plotly` · `streamlit`
- `scipy` · `scikit-learn`
