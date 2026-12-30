# UrbanCool India: Explainable AI-Based Multi-City Urban Heat Vulnerability Mapping and Green Infrastructure Recommendation

UrbanCool India maps heat vulnerability across Chennai, Delhi and Bengaluru on a 500 m grid. It scales indicators within each city and gives equal weight to three components: **(Exposure + Sensitivity + (1 − Adaptive capacity)) / 3**. An XGBoost model estimates how much hotter or cooler each cell is than the city median, and SHAP shows how each input contributes to that prediction. The Streamlit app lets you explore individual cells, compare green infrastructure recommendations, test vegetation changes with a what-if tool and use a budget planner to choose sites for a given number of interventions.

## Team

**[Utkarsh Raj](https://github.com/GoD-Shadow0)** and **[Anushka Sharma](https://github.com/ianushkasharma)**<br>
B.Tech CSE, SRM Institute of Science and Technology, Kattankulathur  
Major project 21CSP401L · Guided by Dr. G Venkatesan

## Key results

Across 10,413 cells, the main model achieved **R² of 0.829** and **root mean squared error (RMSE) of 0.887 °C** when validation held out entire 5 km blocks. To test how well the model transfers to a new city, we also trained on two cities at a time and tested on the third.

### Baseline comparison

The last three columns show R² when the named city was left out of training. Higher R² and lower RMSE indicate better predictions.

| Model | Spatial-block CV R² | CV RMSE (°C) | Chennai R² | Delhi R² | Bengaluru R² |
|---|---:|---:|---:|---:|---:|
| Mean of training data (no model) | -0.021 | 2.168 | -0.061 | -0.028 | -0.018 |
| Linear regression (ridge) | 0.758 | 1.056 | 0.484 | 0.729 | 0.658 |
| Random forest | 0.846 | 0.842 | 0.556 | 0.613 | 0.714 |
| XGBoost, no monotone constraints | 0.852 | 0.825 | 0.575 | 0.532 | 0.699 |
| **XGBoost with monotone constraints (ours)** | **0.829** | **0.887** | **0.520** | **0.613** | **0.523** |

Unconstrained XGBoost scored highest on spatial-block validation. The main model uses constraints to keep selected relationships consistent. For example, increasing green cover alone cannot raise predicted temperature.

### What if vegetation cover increased by 10 percentage points?

The app applies the increase to every cell, capped by available land. For example, 20% cover becomes 30% where space allows. The table compares the mean change in land surface temperature from the 20-model ensemble with a separate regression estimate. Negative values indicate cooling.

| City | Whole-city what-if change (°C) | Simple regression per 10 percentage points (°C) |
|---|---:|---:|
| Chennai | -1.12 | -0.32 |
| Delhi | -0.96 | -0.66 |
| Bengaluru | -1.08 | -0.58 |

The [model metrics](data/models/metrics.json) include the validation and regression results. The [analysis results](data/models/analysis.json) include the baseline comparison and tests of different index weights.

## Limitations

- Land surface temperature measures the skin temperature of surfaces such as roads and roofs. It does not measure the air temperature people experience.
- Accuracy in an unseen city is moderate. Local validation matters before applying the model elsewhere.
- The what-if model is weaker than the main model (spatial-block R² of 0.546 and RMSE of 1.447 °C). It estimates more cooling than the simple regression in all three cities. Treat the estimates as indicative. They cannot establish cause and effect.
- Population counts come from a modelled grid, so the number of people at a proposed site is an estimate.
- Rankings stayed broadly stable when we gave one component half the weight, but the boundaries of the top 10% of cells shifted. In Delhi, only 38.4% of the original hotspots remained when low adaptive capacity received half the weight.
- Scores describe vulnerability relative to other cells in the same city. They cannot be used to compare cities directly.

## How to run

From the repository root, install the dependencies and start the app.

```bash
pip install -r requirements.txt
python -m streamlit run app/app.py
```

The app uses the included data and trained models. You can run it without downloading raw data or training a model.

The full pipeline runs in this order: `grid` → `gee` → `osm` → `clean` → `index` → `train` → `analyze`. The raw satellite data pull requires a Google Earth Engine account. The raw downloads are not included in this repository.

## Repository contents

| Path | Contents |
|---|---|
| `app/` | Streamlit interface |
| `urbancool/` | Python pipeline, models and scenario calculations |
| `data/processed/` | Cell-level vulnerability tables for the three cities |
| `data/models/` | Trained models, SHAP values, metrics and analysis results |
| `data/raw/grid/` | 500 m grid geometries for each city |
| `config.yaml` | City settings, grid size and index weights |

## Data sources and licences

| Source | Credit and licence |
|---|---|
| Landsat 8/9 Collection 2 Level 2 | USGS/NASA |
| Sentinel-2 | ESA/Copernicus |
| ESA WorldCover 10 m | ESA WorldCover, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| WorldPop | WorldPop, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| VIIRS night lights | NASA/NOAA |
| SRTM elevation | NASA |
| ERA5-Land | Copernicus Climate Change Service |
| OpenStreetMap | Data © OpenStreetMap contributors, [ODbL](https://www.openstreetmap.org/copyright) |

We release the derived data in `data/processed/` for academic use with the same attribution. Please credit the sources above and follow their respective licence terms.
