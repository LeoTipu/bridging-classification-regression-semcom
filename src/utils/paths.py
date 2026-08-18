"""
Loads dataset paths from configs/paths.yaml so that no script contains
a hardcoded, machine-specific path.

Usage (from any script under src/):

    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "utils"))
    from paths import load_paths

    paths = load_paths()
    PATH_TRAIN_IMG = paths["train_img"]
"""

import os
import yaml


def load_paths(config_path=None):
    """
    Load and resolve dataset paths from configs/paths.yaml.

    Parameters
    ----------
    config_path : str, optional
        Path to the YAML config file. If not given, resolves to
        <repo_root>/configs/paths.yaml automatically, based on the
        location of this file.

    Returns
    -------
    dict
        Mapping of path names (e.g. "train_img", "val_seg") to
        fully resolved filesystem paths.
    """
    if config_path is None:
        here = os.path.dirname(os.path.abspath(__file__))
        repo_root = os.path.abspath(os.path.join(here, "..", ".."))
        config_path = os.path.join(repo_root, "configs", "paths.yaml")

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    root = cfg["data_root"]
    resolved = {}
    for key, value in cfg.items():
        if key == "data_root":
            continue
        resolved[key] = value.replace("${data_root}", root)

    return resolved
