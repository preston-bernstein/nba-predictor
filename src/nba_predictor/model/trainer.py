from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from nba_predictor import config
from nba_predictor.domain.schema import FEATURE_ORDER
from nba_predictor.model import metrics as metrics_mod
from nba_predictor.model.datasets import (
    baseline_stats,
    load_features,
    pick_features,
    time_split,
    to_xy,
)
from nba_predictor.model.models import get_models
from nba_predictor.model.select import persist_best_model, pick_best, write_metrics


@dataclass(frozen=True)
class TrainSettings:
    pref_features: Iterable[str] = FEATURE_ORDER
    min_features: int = 2
    test_frac: float = 0.25


class Trainer:
    """
    Orchestrates the ML training flow:
      - load features
      - choose usable feature columns
      - time-based split
      - train 1+ models
      - pick best (ROC-AUC, then accuracy)
      - persist stable model path + write metrics

    You can override feats_path/art_dir for tests or experiments;
    defaults come from nba_predictor.config.
    """

    def __init__(
        self,
        feats_path: Path | None = None,
        art_dir: Path | None = None,
        settings: TrainSettings | None = None,
    ) -> None:
        settings = settings or TrainSettings()
        self.feats_path = feats_path or config.FEATS
        self.art_dir = art_dir or config.ART_DIR
        self.pref_features = list(settings.pref_features)
        self.min_features = int(settings.min_features)
        self.test_frac = float(settings.test_frac)

    def prepare_data(self) -> tuple[pd.DataFrame, list[str], pd.DataFrame, pd.DataFrame]:
        df = load_features(self.feats_path)
        used = pick_features(df, self.pref_features, self.min_features)
        train_df, test_df = time_split(df, test_frac=self.test_frac)
        return df, used, train_df, test_df

    def train_models(
        self,
        model_names: Iterable[str],
        feature_names: list[str],
        split: metrics_mod.Split,
    ) -> dict[str, dict[str, float]]:
        runs: dict[str, dict[str, float]] = {}
        for name, model in get_models(model_names):
            m = metrics_mod.fit_and_score(model, split)
            # Persist the exact trained feature order on the model itself so
            # serving can validate against it instead of guessing (see
            # src/service/routes.py's feature_columns_ check).
            model.feature_columns_ = list(feature_names)
            # ensure artifact dir exists before dumping
            self.art_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, self.art_dir / f"model-{name}.joblib")
            runs[name] = m
        return runs

    def run(self, model_names: Iterable[str] = ("logreg",)) -> dict[str, Any]:
        # 1) prep
        _, used_feats, train_df, test_df = self.prepare_data()
        split = metrics_mod.Split(*to_xy(train_df, used_feats), *to_xy(test_df, used_feats))

        # 2) train each requested model
        runs = self.train_models(model_names, used_feats, split)

        # 3) choose best & persist stable path
        best_name, best_metrics = pick_best(runs)
        persist_best_model(self.art_dir, best_name)

        # 4) assemble metrics & write
        base = baseline_stats(test_df)
        combined = {
            # flat metrics for best model (keeps existing tests happy)
            "n_train": best_metrics["n_train"],
            "n_test": best_metrics["n_test"],
            "accuracy": best_metrics["accuracy"],
            "roc_auc": best_metrics["roc_auc"],
            # extras
            "features_used": used_feats,
            "best_model": best_name,
            "runs": runs,
            **base,
        }
        write_metrics(self.art_dir, combined)
        return combined
