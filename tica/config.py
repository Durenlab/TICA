"""Configuration.

Every script takes ``--config path/to/config.yaml``; no data path appears in
the code. Start from ``config.example.yaml``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml


class Config(dict):
    """A ``dict`` whose nested entries are reachable by dotted key.

    >>> cfg = Config.load("config.yaml")
    >>> cfg.get_path("training.openness")           # doctest: +SKIP
    PosixPath('/data/openness_42samples.tsv')
    """

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Copy config.example.yaml to config.yaml "
                "and edit the paths for your machine."
            )
        with open(path) as fh:
            cfg = cls(yaml.safe_load(fh) or {})
        cfg["_config_path"] = str(path.resolve())
        return cfg

    def get(self, dotted: str, default=None):  # type: ignore[override]
        node = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def require(self, dotted: str):
        value = self.get(dotted, None)
        if value is None:
            raise KeyError(f"'{dotted}' is missing from {self['_config_path']}")
        return value

    def get_path(self, dotted: str) -> Path:
        p = Path(str(self.require(dotted))).expanduser()
        if str(p).startswith("/path/to"):
            raise ValueError(
                f"'{dotted}' is still the placeholder from config.example.yaml; "
                "set a real path in your config.yaml."
            )
        return p


def add_config_argument(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the ``--config`` option every TICA script shares."""
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="path to config.yaml (default: ./config.yaml)",
    )
    return parser
