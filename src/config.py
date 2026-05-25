from pathlib import Path
import yaml


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_paths_config() -> dict:
    root = get_project_root()
    config_path = root / "configs" / "paths.yaml"

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config


def resolve_path(relative_path: str) -> Path:
    return get_project_root() / relative_path