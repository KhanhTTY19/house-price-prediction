# House price prediction from online real-estate listings

IT4142E Introduction to Data Science, HUST: capstone project.
Goal: predict the asking price of a house and a low / mid / high price segment from online sale listings.

## Status

Data collection and data cleaning are done. Exploratory analysis, modelling, evaluation and the web demo are the next stage.

## Data

Two sources (asking prices, not sale prices):

- Chợ Tốt, through the JSON endpoint its own website uses (`gateway.chotot.com/v1/public/ad-listing`).
- Alonhadat.com.vn, from the list and detail pages of sale ads.

**The raw and cleaned data are not in this repository and must not be published.** The `data/` folder is ignored by Git.
Seller names, phone numbers and account details are not collected; phone numbers inside descriptions are masked.

## Pipeline

Run from this folder, in this order:

| Step | Script | What it does |
|---|---|---|
| 1 | `crawl_chotot.py` | Collects Chợ Tốt ads (max 50 per call, at least 3 s between calls, stops on any non-200) |
| 2 | `crawl_alonhadat_pilot.py` | Collects Alonhadat list pages (checks robots.txt, 5 s between requests) |
| 3 | `crawl_alonhadat_selenium.py` | Browser-based crawl of list and detail pages (at least 10 s between page loads; a person solves any CAPTCHA) |
| 4 | `merge_sources.py` | Merges both sources into one table, unifies names, drops duplicate ids and invalid ads, cuts the lowest and highest 1% of price per m² |
| 5 | `clean_text.py` | Cleans descriptions, masks prices, derives text features, fills floors, width and length from text |
| 6 | `make_figures.py` | Draws the price histograms in `figures/` |

`full_analysis.py`, `pilot_analysis.py`, `pilot_checks.py` and `learning_curve.py` are early experiments for the modelling stage and are not final.

## Setup

```
pip install -r requirements.txt
```

Python 3.8 or newer. The Selenium crawler needs Google Chrome.

## Libraries

pandas, NumPy, scikit-learn, XGBoost, Requests, Beautiful Soup, lxml, Selenium, Matplotlib.
Pilot scripts and slides were drafted with Claude Code.
