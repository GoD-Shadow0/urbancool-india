"""Synthetic DEMO data for the prototype. NOT real measurements.

Creates rough city outlines (hand-drawn, approximate) and fabricates satellite/OSM tables with the SAME columns the
real GEE/OSM steps produce, then runs the real grid -> clean -> index code on them. So when real CSVs exist, the app
works unchanged: point it at the real data folder.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import yaml
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

from . import load_config, city_dirs

CITIES = {
    "chennai": dict(epsg=32644, months=[4, 5, 6], base=35.5, peak_density=30000, t2m=37.5, dew=22.0, coast="east",
                    outline=[(80.17, 13.19), (80.31, 13.20), (80.32, 13.10), (80.28, 12.96), (80.26, 12.87), (80.22, 12.85), (80.15, 12.88), (80.14, 13.00), (80.15, 13.12)],
                    centre=(80.2707, 13.0827)),
    "delhi": dict(epsg=32643, months=[4, 5, 6], base=38.0, peak_density=35000, t2m=40.5, dew=12.0, coast=None,
                  outline=[(76.84, 28.88), (77.10, 28.88), (77.34, 28.85), (77.35, 28.68), (77.33, 28.53), (77.22, 28.42), (77.05, 28.40), (76.90, 28.50), (76.84, 28.62)],
                  centre=(77.2090, 28.6139)),
    "bengaluru": dict(epsg=32643, months=[3, 4, 5], base=33.0, peak_density=18000, t2m=34.5, dew=17.0, coast=None,
                      outline=[(77.46, 13.08), (77.62, 13.10), (77.75, 13.05), (77.78, 12.93), (77.74, 12.83), (77.62, 12.82), (77.50, 12.84), (77.45, 12.94)],
                      centre=(77.5946, 12.9716)),
}


def _field(rows, cols, rng, sigma):
    f = gaussian_filter(rng.normal(size=(rows, cols)), sigma)
    return (f - f.min()) / (f.max() - f.min())


def _fake_city(grid, name, p, rng):
    n = len(grid)
    c, r = grid["col"].to_numpy(), grid["row"].to_numpy()
    R, C = r.max() + 1, c.max() + 1
    cen = gpd.GeoSeries(gpd.points_from_xy([p["centre"][0]], [p["centre"][1]]), crs=4326).to_crs(p["epsg"]).iloc[0]
    xy = np.c_[grid.geometry.centroid.x.to_numpy(), grid.geometry.centroid.y.to_numpy()]
    d_km = np.hypot(xy[:, 0] - cen.x, xy[:, 1] - cen.y) / 1000.0
    scale = np.percentile(d_km, 90)
    core = np.exp(-(d_km / (0.55 * scale)) ** 2)
    subs = np.zeros(n)
    for _ in range(3):
        k = rng.integers(n)
        subs += 0.5 * np.exp(-(np.hypot(xy[:, 0] - xy[k, 0], xy[:, 1] - xy[k, 1]) / 1000 / (0.18 * scale)) ** 2)
    urban = np.clip(0.75 * core + subs, 0, 1.1) * (0.8 + 0.4 * _field(R, C, rng, 3)[r, c])
    built = np.clip(0.12 + 0.8 * urban / urban.max() + rng.normal(0, 0.04, n), 0.02, 0.97)
    patches = (_field(R, C, rng, 2.5)[r, c] > 0.82) * rng.uniform(0.3, 0.7, n)           # parks / tree patches
    green = np.clip((1 - built) * rng.uniform(0.25, 0.8, n) + patches * (1 - built), 0, 1)
    water = (_field(R, C, rng, 4)[r, c] > 0.965).astype(float) * rng.uniform(0.5, 1.0, n)
    built, green = built * (1 - water), green * (1 - water)
    albedo = np.clip(0.13 + 0.06 * rng.random(n) + 0.04 * (1 - green) * rng.random(n), 0.05, 0.4)
    coast = 0.0
    if p["coast"] == "east":
        coast = -2.5 * np.clip((xy[:, 0] - np.percentile(xy[:, 0], 70)) / (xy[:, 0].max() - np.percentile(xy[:, 0], 70)), 0, 1)
    lst = p["base"] + 8.5 * built - 4.8 * green - 14 * (albedo - 0.17) + coast - 3.0 * water \
        + 0.6 * (_field(R, C, rng, 5)[r, c] - 0.5) * 4 + rng.normal(0, 0.7, n)
    ndvi = np.clip(0.07 + 0.68 * green + rng.normal(0, 0.04, n), -0.1, 0.9)
    ndbi = np.clip(-0.28 + 0.55 * built + rng.normal(0, 0.03, n), -0.6, 0.6)
    density = p["peak_density"] * built ** 1.5 * rng.lognormal(0, 0.35, n)
    pop = density * 0.25
    kids = pop * np.clip(rng.normal(0.085, 0.02, n), 0.03, 0.2)
    old = pop * np.clip(rng.normal(0.065, 0.02, n), 0.02, 0.2)
    ntl = np.clip(1.5 + 55 * built ** 2 * rng.uniform(0.5, 1.3, n), 0, None)
    elev = 700 + 30 * _field(R, C, rng, 6)[r, c] if name == "bengaluru" else (10 + 5 * _field(R, C, rng, 6)[r, c] if name == "chennai" else 215 + 15 * _field(R, C, rng, 6)[r, c])

    gee = pd.DataFrame({
        "cell_id": grid["cell_id"], "lst_c": lst, "lst_n": rng.integers(4, 22, n),
        "lst_valid": np.clip(rng.normal(0.96, 0.05, n), 0.3, 1), "albedo": albedo, "elev": elev,
        "slope": rng.uniform(0, 3, n), "ndvi": ndvi, "ndbi": ndbi, "mndwi": np.clip(-0.45 + 0.9 * water + rng.normal(0, 0.05, n), -1, 1),
        "wc_tree": 0.55 * green, "wc_shrub": 0.15 * green, "wc_grass": 0.30 * green, "wc_crop": 0.0,
        "wc_built": built, "wc_bare": np.clip(1 - built - green - water, 0, 1), "wc_water": water, "ntl": ntl,
        "pop": pop, "pop_children": kids, "pop_elderly": old})
    gee.loc[rng.choice(n, max(3, n // 120), replace=False), ["lst_c", "ndvi", "ndbi"]] = np.nan   # cloud gaps
    # --- OSM-like table
    bldg = np.clip(0.55 * built + rng.normal(0, 0.03, n), 0, 0.85)
    road = np.clip(6000 + 24000 * built * rng.uniform(0.6, 1.2, n), 0, None)
    tree = cKDTree(xy)

    def nearest_dist(mask, k_default=5000.0):
        if mask.sum() == 0:
            return np.full(n, k_default)
        d, _ = cKDTree(xy[mask]).query(xy)
        return np.minimum(d, k_default)
    hosp = rng.choice(n, max(8, n // 150), replace=False, p=(built / built.sum()))
    hmask = np.zeros(n, bool); hmask[hosp] = True
    osm = pd.DataFrame({"cell_id": grid["cell_id"], "bldg_cover": bldg, "road_density": road,
                        "green_frac": np.clip(green * 0.6, 0, 1), "water_frac": water,
                        "dist_green_m": nearest_dist(green > 0.55), "dist_water_m": nearest_dist(water > 0.3),
                        "dist_health_m": nearest_dist(hmask)})
    return gee, osm


def demo_config(base_cfg, root):
    cfg = json.loads(json.dumps(base_cfg))
    cfg["paths"] = {"data_dir": str(root / "data"), "reports_dir": str(root / "reports")}
    cfg["cities"] = {k: {"place": k, "boundary_file": str(root / "outlines" / f"{k}.geojson"),
                         "utm_epsg": v["epsg"], "months": v["months"]} for k, v in CITIES.items()}
    return cfg


def build_demo(config_path="config.yaml", root="demo_data", seed=7):
    """Generate demo raw tables, then run the REAL grid -> clean -> index -> train code on them."""
    from . import grid as G, clean as C, cli, modeling
    root = Path(root)
    rng = np.random.default_rng(seed)
    cfg = demo_config(load_config(config_path), root)
    (root / "outlines").mkdir(parents=True, exist_ok=True)
    for k, v in CITIES.items():
        gpd.GeoDataFrame(geometry=[Polygon(v["outline"])], crs=4326).to_file(root / "outlines" / f"{k}.geojson", driver="GeoJSON")
    cfg_path = root / "config_demo.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    for city, p in CITIES.items():
        d = city_dirs(cfg, city)
        b = G.fetch_boundary(city, cfg["cities"][city]["boundary_file"])
        grid = G.make_grid(b, city, p["epsg"], cfg["grid"]["size_m"], cfg["grid"]["min_cover"])
        G.save_grid(grid, b, d, city)
        G.preview_png(grid, b, d["reports"] / f"{city}_grid_preview.png", city)
        gee, osm = _fake_city(grid, city, p, rng)
        gee.to_csv(d["gee"] / f"{city}_features.csv", index=False)
        osm.to_csv(d["osm"] / f"{city}_osm.csv", index=False)
        (d["gee"] / f"{city}_climate.json").write_text(json.dumps({"t2m_max_c": p["t2m"], "dewpoint_c": p["dew"]}))
        print(f"[{city}] demo grid {len(grid):,} cells")
    cli.main(["clean", "--config", str(cfg_path)])
    cli.main(["index", "--config", str(cfg_path)])
    frames = [pd.read_csv(Path(cfg["paths"]["data_dir"]) / "processed" / f"{c}_vulnerability.csv") for c in CITIES]
    df = pd.concat(frames, ignore_index=True)
    _, metrics = modeling.train_all(df, Path(cfg["paths"]["data_dir"]) / "models")
    (root / "DEMO_DATA.txt").write_text("Synthetic demo data. Not real measurements.\n")
    print("spatial CV:", metrics["spatial_block_cv"], "\nleave-one-city-out:", metrics["leave_one_city_out"])
    return cfg_path
