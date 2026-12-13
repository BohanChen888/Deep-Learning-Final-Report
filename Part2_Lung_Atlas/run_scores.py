"""Recreate the full score table from the three bundled embeddings."""
import argparse
from pathlib import Path
import jax
import numpy as np
import pandas as pd
from evaluate import evaluate_embedding

ROOT = Path(__file__).resolve().parent
METHODS = {"pca": "PCA", "harmony": "PCA + Harmony", "scvi": "scVI"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=METHODS, help="Score only this representation")
    args = parser.parse_args()
    metadata = pd.read_csv(ROOT / "metadata.csv", index_col="index")
    selected = [args.method] if args.method else list(METHODS)
    rows = []
    with np.load(ROOT / "embeddings.npz", allow_pickle=False) as data:
        cell_ids = pd.Index(data["cell_ids"])
        for key in selected:
            frame = pd.DataFrame(data[key], index=cell_ids)
            row = evaluate_embedding(frame, metadata, METHODS[key])
            rows.append(row)
            print(row.to_string(), flush=True)
            jax.clear_caches()
    destination = ROOT / (f"score_{args.method}.csv" if args.method else "scores.csv")
    pd.concat(rows).to_csv(destination)


if __name__ == "__main__":
    main()
