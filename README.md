# The Spanish Construction Market - a Madrid Real Estate Study

Final project for **Economic Modeling & Simulation**.  The notebook
applies NumPy / Pandas data manipulation, linear regression, logistic
regression and time-series analysis to the **Madrid Real Estate Market**
dataset - 21,742 residential listings scraped from idealista.com and
published on Kaggle.

## Open in Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TimTimaTim/modeling_project/blob/claude/spanish-construction-market-m5o6M/spanish_construction_market.ipynb)

Direct link:

```
https://colab.research.google.com/github/TimTimaTim/modeling_project/blob/claude/spanish-construction-market-m5o6M/spanish_construction_market.ipynb
```

The notebook is self-contained: on first run it pulls the CSV straight
from this branch on `raw.githubusercontent.com`, so no upload step is
needed.

## Dataset

| Field | Value |
|---|---|
| Name | *Madrid Real Estate Market* |
| Source | Kaggle - [`cmercadog/madrid-real-estate-market`](https://www.kaggle.com/datasets/cmercadog/madrid-real-estate-market) |
| Origin | Scraped from idealista.com (July 2020) |
| Size | **21,742 rows x 47 columns** (after dropping 10 fully-empty columns from the raw file) |
| Licence | CC0 1.0 (public domain) |

The dataset covers every residential property listed for sale or rent
inside the city of Madrid at the time of scraping, with structural
attributes (m^2 built, rooms, bathrooms, build year), the full price
information, an `is_new_development` flag, and ~25 boolean amenity
features (lift, A/C, terrace, pool, parking, ...).

## What the notebook covers

1. **Dataset description** - source, structure, units, coverage.
2. **Data cleaning** - drop rent listings, restrict `built_year` to a
   plausible 1850-2024 window, fill missing-amenity NaNs with False,
   cap the top-1% luxury tail, engineer `price_per_m2`, `log_price`
   and `decade`.
3. **Exploratory data analysis** - summary statistics plus five
   visualisations (log-price histogram, price-vs-surface scatter,
   EUR/m^2 by decade-built, amenity premium bar chart, correlation
   heatmap).
4. **Linear regression** - regress `log(buy_price)` on construction
   features and amenities (test R^2 well above 0.7).
5. **Logistic regression** - predict `is_new_development` from
   physical and amenity features, evaluated with classification report
   and confusion matrix.
6. **Time-series analysis** - aggregate the data by `built_year` to
   trace Madrid's century-long construction activity (Civil War, post-war
   *desarrollismo*, 2008 collapse), then run a seasonal decomposition
   and a linear trend on the build-year price gradient.
7. **Conclusions and limitations.**

## Repository layout

```
modeling_project/
├── README.md
├── spanish_construction_market.ipynb   # main deliverable (open in Colab)
├── build_notebook.py                   # rebuilds the notebook from source
└── data/
    └── houses_Madrid.csv               # 21,742 listings x 47 columns
```

## Running locally

```bash
pip install numpy pandas matplotlib scikit-learn statsmodels jupyter
jupyter notebook spanish_construction_market.ipynb
```
