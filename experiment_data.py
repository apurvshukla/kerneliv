#!/usr/bin/env python3
"""
Persistent Experiment Data Store
=================================

Central data store for all Kernel-IV experiments. Each experiment run
appends its results to a single pickle file, keyed by experiment name
and configuration. This lets us:

    1. Regenerate any plot without re-running experiments.
    2. Compare across runs and configurations.
    3. Incrementally add new experiments or re-run subsets.

Usage:
    from experiment_data import ExperimentStore

    store = ExperimentStore("results/experiment_data.pkl")

    # Save results
    store.save("rkhs_regression", config={"ls": 0.6, "rho": 0.9},
               data={"final_mse": {...}, "mse_ts": {...}, ...})

    # Load all results for an experiment
    results = store.load("rkhs_regression")

    # Load specific config
    results = store.load("rkhs_regression", config={"ls": 0.6, "rho": 0.9})

    # List all experiments
    store.list_experiments()

Authors: Apurv Shukla, Debabrota Basu
"""

from __future__ import annotations
import os
import pickle
import copy
import time
import hashlib
import json
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


def _config_key(config: Dict) -> str:
    """Deterministic string key from a config dict (sorted, JSON-serialized)."""
    # Convert numpy types to Python natives for JSON serialization
    def _convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    cleaned = {k: _convert(v) for k, v in sorted(config.items())}
    return json.dumps(cleaned, sort_keys=True)


class ExperimentStore:
    """
    Persistent experiment data store backed by a pickle file.

    Structure:
        {
            "experiment_name": {
                config_key_1: {
                    "config": {...},
                    "data": {...},
                    "timestamp": "2024-...",
                    "metadata": {...},
                },
                config_key_2: { ... },
                ...
            },
            ...
        }

    Each config_key is a deterministic JSON string of the config dict.
    Data values can contain numpy arrays — they are pickled directly.
    """

    def __init__(self, path: str):
        self.path = path
        self._store: Dict[str, Dict[str, Dict]] = {}
        self._load_from_disk()

    def _load_from_disk(self) -> None:
        """Load existing store from disk, or start empty."""
        if os.path.exists(self.path):
            try:
                with open(self.path, "rb") as f:
                    self._store = pickle.load(f)
            except (pickle.UnpicklingError, EOFError, Exception) as e:
                print(f"[ExperimentStore] Warning: could not load {self.path}: {e}")
                print(f"[ExperimentStore] Starting with empty store.")
                self._store = {}
        else:
            self._store = {}

    def _save_to_disk(self) -> None:
        """Write store to disk (atomic via temp file + rename)."""
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp_path = self.path + ".tmp"
        with open(tmp_path, "wb") as f:
            pickle.dump(self._store, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, self.path)

    def save(
        self,
        experiment: str,
        config: Dict,
        data: Dict,
        metadata: Optional[Dict] = None,
        overwrite: bool = True,
    ) -> str:
        """
        Save experiment results.

        Args:
            experiment: Name of the experiment (e.g., "rkhs_regression")
            config: Configuration dict (e.g., {"ls": 0.6, "rho": 0.9, "T": 2000})
            data: Results dict (can contain numpy arrays)
            metadata: Optional metadata (e.g., {"n_runs": 8, "seed": 0})
            overwrite: If True, overwrite existing entry for same config

        Returns:
            The config key string used for storage.
        """
        key = _config_key(config)

        if experiment not in self._store:
            self._store[experiment] = {}

        if key in self._store[experiment] and not overwrite:
            print(f"[ExperimentStore] Skipping existing: {experiment} / {key}")
            return key

        self._store[experiment][key] = {
            "config": copy.deepcopy(config),
            "data": data,  # note: not deep-copied to avoid huge memory overhead
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "metadata": metadata or {},
        }

        self._save_to_disk()
        return key

    def load(
        self,
        experiment: str,
        config: Optional[Dict] = None,
    ) -> Optional[Dict]:
        """
        Load experiment results.

        Args:
            experiment: Name of the experiment
            config: If provided, load specific config. Otherwise, return all.

        Returns:
            If config given: single result dict {"config", "data", "timestamp", "metadata"}
            If config=None: dict of all config_key → result dicts for this experiment
            None if experiment or config not found.
        """
        if experiment not in self._store:
            return None

        if config is not None:
            key = _config_key(config)
            return self._store[experiment].get(key, None)

        return self._store[experiment]

    def load_data(
        self,
        experiment: str,
        config: Dict,
    ) -> Optional[Dict]:
        """Convenience: load just the data dict for a specific config."""
        result = self.load(experiment, config)
        if result is not None:
            return result["data"]
        return None

    def has(self, experiment: str, config: Optional[Dict] = None) -> bool:
        """Check if an experiment (optionally with specific config) exists."""
        if experiment not in self._store:
            return False
        if config is None:
            return True
        key = _config_key(config)
        return key in self._store[experiment]

    def list_experiments(self) -> List[str]:
        """List all experiment names."""
        return list(self._store.keys())

    def list_configs(self, experiment: str) -> List[Dict]:
        """List all configs for an experiment."""
        if experiment not in self._store:
            return []
        return [entry["config"] for entry in self._store[experiment].values()]

    def summary(self) -> str:
        """Print a summary of all stored experiments."""
        lines = [f"ExperimentStore: {self.path}"]
        lines.append(f"  Total experiments: {len(self._store)}")
        for exp_name, configs in self._store.items():
            lines.append(f"  {exp_name}: {len(configs)} configs")
            for key, entry in configs.items():
                cfg = entry["config"]
                ts = entry["timestamp"]
                meta = entry.get("metadata", {})
                # Compact config display
                cfg_str = ", ".join(f"{k}={v}" for k, v in sorted(cfg.items()))
                lines.append(f"    [{ts}] {cfg_str}")
                if meta:
                    meta_str = ", ".join(f"{k}={v}" for k, v in sorted(meta.items()))
                    lines.append(f"      metadata: {meta_str}")
        return "\n".join(lines)

    def delete(self, experiment: str, config: Optional[Dict] = None) -> bool:
        """Delete an experiment or a specific config."""
        if experiment not in self._store:
            return False
        if config is None:
            del self._store[experiment]
        else:
            key = _config_key(config)
            if key not in self._store[experiment]:
                return False
            del self._store[experiment][key]
        self._save_to_disk()
        return True

    def __repr__(self) -> str:
        n_total = sum(len(v) for v in self._store.values())
        return (f"ExperimentStore({self.path!r}, "
                f"{len(self._store)} experiments, {n_total} configs)")


# ═══════════════════════════════════════════════════════════════════════════
# Convenience functions for use in experiment scripts
# ═══════════════════════════════════════════════════════════════════════════

_DEFAULT_STORE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "experiment_results.pkl"
)

_global_store: Optional[ExperimentStore] = None


def get_store(path: Optional[str] = None) -> ExperimentStore:
    """Get (or create) the global experiment store singleton."""
    global _global_store
    if _global_store is None or (path is not None and _global_store.path != path):
        _global_store = ExperimentStore(path or _DEFAULT_STORE_PATH)
    return _global_store


def save_experiment(
    experiment: str,
    config: Dict,
    data: Dict,
    metadata: Optional[Dict] = None,
    store_path: Optional[str] = None,
) -> None:
    """Save experiment results to the global store."""
    store = get_store(store_path)
    store.save(experiment, config, data, metadata)
    print(f"[ExperimentStore] Saved: {experiment} "
          f"({', '.join(f'{k}={v}' for k, v in sorted(config.items()))})")


def load_experiment(
    experiment: str,
    config: Optional[Dict] = None,
    store_path: Optional[str] = None,
) -> Optional[Dict]:
    """Load experiment results from the global store."""
    store = get_store(store_path)
    return store.load(experiment, config)
