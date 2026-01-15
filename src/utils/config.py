"""
YAML-based configuration loader with dot-access and overrides.
"""
from typing import Any, Dict
import yaml
import argparse


class Config(dict):
    """Dictionary with attribute-style access."""
    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError:
            raise AttributeError(item)

    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__



def load_config(path: str) -> Config:
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    return Config(data)


def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override into base."""
    for k, v in override.items():
        if isinstance(v, dict) and k in base and isinstance(base[k], dict):
            base[k] = merge_configs(base[k], v)
        else:
            base[k] = v
    return base


def parse_cli_overrides():
    """Parse --key.subkey=value style overrides."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--override", nargs="*", default=[])
    args, _ = parser.parse_known_args()
    overrides = {}
    for item in args.override:
        key, val = item.split("=", 1)
        keys = key.split(".")
        cur = overrides
        for k in keys[:-1]:
            cur = cur.setdefault(k, {})
        # try to cast val
        try:
            val = yaml.safe_load(val)
        except Exception:
            pass
        cur[keys[-1]] = val
    return overrides
