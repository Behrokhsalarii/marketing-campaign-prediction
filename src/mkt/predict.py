"""Batch prediction CLI with the same contract as the API."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import joblib
import pandas as pd

from mkt.artifact import ModelBundle

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_model(path: str | Path = "models/model.joblib") -> ModelBundle:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model missing: {path}. Train first: python -m mkt.train")
    bundle = joblib.load(path)
    if not isinstance(bundle, ModelBundle):
        raise TypeError("Artifact is not a ModelBundle")
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Score marketing response and apply a frozen contact threshold")
    parser.add_argument("--input", required=True, help="CSV with the 27 raw feature columns; ID is optional")
    parser.add_argument("--output", required=True, help="Output CSV")
    parser.add_argument("--model", default="models/model.joblib")
    parser.add_argument("--sep", default=None, help="Separator; auto-detected when omitted")
    args = parser.parse_args()
    path = Path(args.input)
    if not path.exists():
        parser.error(f"Input does not exist: {path}")
    sep = args.sep
    if sep is None:
        sep = "\t" if "\t" in path.open().readline() else ","
    frame = pd.read_csv(path, sep=sep)
    bundle = load_model(args.model)
    try:
        scores = bundle.score(frame)
    except ValueError as exc:
        parser.error(str(exc))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output, index=False)
    logger.info("Scored %d rows; wrote %s", len(scores), output)


if __name__ == "__main__":
    main()
