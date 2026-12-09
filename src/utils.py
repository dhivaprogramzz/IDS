from pathlib import Path
import joblib
import json


def ensure_dir(path: Path):
    Path(path).mkdir(parents=True, exist_ok=True)


def save_pickle(obj, path: Path):
    ensure_dir(path.parent)
    joblib.dump(obj, path)


def load_pickle(path: Path):
    return joblib.load(path)


def save_json(data, path: Path):
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)
