"""Command line: python -m urbancool <step> [--city NAME] [--config config.yaml]

Steps (run in this order):
  grid       build the 500 m grid + boundary preview            (needs internet if boundary_file is null)
  check-gee  pre-flight check of every Earth Engine dataset id   (needs GEE login)
  gee        extract satellite features per cell                 (needs GEE login, slow)
  osm        extract OpenStreetMap features per cell             (needs internet, slow)
  clean      merge, quality-filter, winsorise, fill, engineer    (offline)
  index      vulnerability index + weight-sensitivity test + maps (offline)
  train      LST model + SHAP + spatial-CV metrics for the app (offline)
  analyze    baselines, ablation, weight schemes, hotspot table for the paper (offline; --geocode adds place names)
  demo       fabricate DEMO data for 3 cities and run grid/clean/index/train on it (offline)
"""
import argparse
import pandas as pd
from . import load_config, city_dirs


def _cities(cfg, name):
    return list(cfg["cities"]) if name in (None, "all") else [name]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="urbancool")
    ap.add_argument("step", choices=["grid", "check-gee", "gee", "osm", "clean", "index", "train", "analyze", "demo"])
    ap.add_argument("--geocode", action="store_true", help="analyze: look up neighbourhood names (needs internet)")
    ap.add_argument("--city", default="all")
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    cities = _cities(cfg, a.city)

    if a.step == "index":
        return run_index(cfg, cities)
    if a.step == "demo":
        from .demo import build_demo
        return build_demo(a.config, "demo_data")
    if a.step == "analyze":
        from . import analysis
        frames = [pd.read_csv(city_dirs(cfg, c)["processed"] / f"{c}_vulnerability.csv") for c in cities]
        d0 = city_dirs(cfg, cities[0])
        res, hot = analysis.run_analysis(pd.concat(frames, ignore_index=True), d0["processed"].parent / "models",
                                         d0["reports"], geocode=a.geocode)
        print("wrote data/models/analysis.json and", d0["reports"] / "analysis")
        for name, m in res["baselines"].items():
            print(f"{name:45s} CV R2 {m['spatial_block_cv']['r2']:.3f}  RMSE {m['spatial_block_cv']['rmse_c']:.2f}")
        return
    if a.step == "train":
        from . import modeling
        frames = [pd.read_csv(city_dirs(cfg, c)["processed"] / f"{c}_vulnerability.csv") for c in cities]
        _, m = modeling.train_all(pd.concat(frames, ignore_index=True), city_dirs(cfg, cities[0])["processed"].parent / "models")
        print("spatial-block CV:", m["spatial_block_cv"], "\nleave-one-city-out:", m["leave_one_city_out"])
        return

    for city in cities:
        cc = cfg["cities"][city]
        d = city_dirs(cfg, city)
        if a.step == "grid":
            from . import grid as G
            b = G.fetch_boundary(cc["place"], cc["boundary_file"])
            g = G.make_grid(b, city, cc["utm_epsg"], cfg["grid"]["size_m"], cfg["grid"]["min_cover"])
            G.save_grid(g, b, d, city)
            G.preview_png(g, b, d["reports"] / f"{city}_grid_preview.png", city)
            print(f"[{city}] {len(g):,} cells of {cfg['grid']['size_m']} m. Check {d['reports'] / (city + '_grid_preview.png')}")
        elif a.step in ("check-gee", "gee"):
            from . import grid as G, gee_features as F
            F.init(cfg["gee"]["project"])
            g = G.load_grid(d, city)
            if a.step == "check-gee":
                import ee
                mnx, mny, mxx, mxy = g.to_crs(4326).total_bounds
                F.check_datasets(ee.Geometry.Rectangle([mnx, mny, mxx, mxy]), cfg["gee"]["years"], cc["months"], cfg["gee"])
            else:
                F.extract_city(g, city, cc["months"], cfg["gee"], d["gee"])
        elif a.step == "osm":
            import geopandas as gpd
            from . import grid as G, osm_features as O
            g = G.load_grid(d, city)
            b = gpd.read_file(d["grid"] / f"{city}_boundary.geojson")
            O.run_city(g, b, cc["utm_epsg"], cfg["osm"]["tile_deg"], cfg["osm"]["sleep_s"], d["osm"], city)
        elif a.step == "clean":
            from . import grid as G, clean as C
            g = G.load_grid(d, city).drop(columns="geometry")
            C.run_city(pd.DataFrame(g), city, d["gee"] / f"{city}_features.csv", d["osm"] / f"{city}_osm.csv",
                       d["gee"] / f"{city}_climate.json", cfg["cleaning"],
                       d["processed"] / f"{city}_features.csv", d["reports"] / f"{city}_data_quality.csv")


def run_index(cfg, cities):
    from . import grid as G, index as I, mapping as M
    frames = []
    for city in cities:
        d = city_dirs(cfg, city)
        f = pd.read_csv(d["processed"] / f"{city}_features.csv")
        frames.append(f[f["keep"]])
    df = pd.concat(frames, ignore_index=True)
    res, nz = I.compute_index(df, cfg["index"])
    sens = I.weight_sensitivity(res, nz, cfg["index"])
    for city in cities:
        d = city_dirs(cfg, city)
        r = res[res["city"] == city]
        r.to_csv(d["processed"] / f"{city}_vulnerability.csv", index=False)
        g = G.load_grid(d, city)
        M.plot_column(g, r, "vuln_index", d["reports"] / f"{city}_vulnerability_map.png", f"{city.title()}: heat vulnerability (hotspots outlined)")
        M.plot_column(g, r, "lst_c", d["reports"] / f"{city}_lst_map.png", f"{city.title()}: median daytime LST (deg C)", mark_hotspots=False)
        print(f"[{city}] {len(r):,} cells; hotspots: {int(r['hotspot'].sum())}; "
              f"main drivers of hotspots:\n{r.loc[r['hotspot'], 'main_driver'].value_counts().to_string()}")
    out = cities[0] if len(cities) == 1 else "all"
    sens.to_csv(city_dirs(cfg, cities[0])["reports"] / f"weight_sensitivity_{out}.csv", index=False)
    print("\nWeight-sensitivity (1.0 = identical to baseline):\n" + sens.round(3).to_string(index=False))
