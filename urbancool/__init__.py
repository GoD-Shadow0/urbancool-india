"""UrbanCool India data pipeline."""
import yaml
from pathlib import Path


def load_config(path="config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def city_dirs(cfg, city):
    base = Path(cfg["paths"]["data_dir"])
    d = {
        "grid": base / "raw" / "grid",
        "gee": base / "raw" / "gee",
        "osm": base / "raw" / "osm",
        "processed": base / "processed",
        "reports": Path(cfg["paths"]["reports_dir"]),
    }
    for p in d.values():
        p.mkdir(parents=True, exist_ok=True)
    return d
