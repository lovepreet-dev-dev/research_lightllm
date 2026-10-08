"""argparse + YAML: a ``--config file.yaml`` supplies defaults, command-line flags win.

YAML keys are the argparse destinations (``--max-steps`` -> ``max_steps``). Unknown
keys are an error, so a typo in a config file cannot silently do nothing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml


def parse_args(parser: argparse.ArgumentParser, argv=None) -> argparse.Namespace:
    parser.add_argument("--config", help="YAML file with default values for these flags")
    argv = sys.argv[1:] if argv is None else argv
    # Read --config with a parser of its own: the full parser would already reject
    # required flags that the config file is about to supply.
    config_only = argparse.ArgumentParser(add_help=False)
    config_only.add_argument("--config")
    pre, _ = config_only.parse_known_args(argv)
    if pre.config:
        with open(pre.config) as f:
            values = yaml.safe_load(f) or {}
        known = {a.dest for a in parser._actions}
        unknown = sorted(set(values) - known)
        if unknown:
            parser.error(f"unknown keys in {pre.config}: {', '.join(unknown)}")
        for action in parser._actions:   # a required flag is satisfied by the config file
            if action.dest in values:
                action.required = False
        parser.set_defaults(**values)
    return parser.parse_args(argv)


def save_args(args: argparse.Namespace, out_dir: str | Path, name: str = "args.json") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / name, "w") as f:
        json.dump(vars(args), f, indent=1, default=str)


def str2bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if str(v).lower() in {"1", "true", "yes", "y"}:
        return True
    if str(v).lower() in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {v!r}")
