"""Train Lung Atlas scVI ablations and score them with the team's Part B code."""

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()



PART_A_CANDIDATES = [Path("partA_XiaoxuanHou") / "partA_outputs", Path("partA_outputs")]
PART_B_CANDIDATES = [Path("PartB_Lung_Atlas_Official") / "Part2_Lung_Atlas", Path("Part2_Lung_Atlas")]


def _locate(candidates, marker):
    for root in (HERE, *HERE.parents):
        for relative in candidates:
            folder = root / relative
            if (folder / marker).is_file():
                return folder
    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Searched {HERE} and its parent directories for {marker} without success (tried: {tried}).")


def part_a_dir():
    return _locate(PART_A_CANDIDATES, "lung_atlas_processed_scvi.h5ad")


def part_b_dir():
    return _locate(PART_B_CANDIDATES, "evaluate.py")


@dataclass(frozen=True)
class Setting:
    label: str
    n_latent: int = 30
    gene_likelihood: str = "nb"
    batch_key: str | None = "batch"


BASELINE = Setting("Part A scVI")
VARIANTS = {
    "latent10": Setting("10 latent dimensions", n_latent=10),
    "zinb": Setting("ZINB likelihood", gene_likelihood="zinb"),
    "no_batch": Setting("No batch covariate", batch_key=None),
}
METRICS = ["Batch ASW", "Cell-type ASW", "ARI", "NMI"]


def train(args):
    import anndata as ad
    import numpy as np
    import scanpy as sc
    import scvi
    import torch
    from scipy import sparse

    seed = 0
    adata = ad.read_h5ad(part_a_dir() / "lung_atlas_processed_scvi.h5ad")
    if adata.shape != (32472, 2000) or not adata.obs_names.is_unique:
        raise ValueError("Expected the Part A handoff with 32,472 unique cells and 2,000 genes.")

    # Reuse the exact counts (including fractional SoupX-adjusted entries).
    # A fresh AnnData keeps the Part A scVI registry out of each trial.
    counts = sparse.csr_matrix(adata.layers["counts"], dtype=np.float32)
    if not np.isfinite(counts.data).all() or (counts.data < 0).any():
        raise ValueError("Counts must be finite and nonnegative.")
    obs = adata.obs[["batch", "cell_type"]].copy()
    if obs.isna().any().any():
        raise ValueError("Expected complete batch and cell-type annotations.")
    var = adata.var[[]].copy()
    del adata

    torch.set_float32_matmul_precision("high")
    for key in args.variant or VARIANTS:
        setting = VARIANTS[key]
        destination = args.output / f"{key}.npz"
        if destination.exists():
            raise FileExistsError(f"Existing trial: {destination}. Use a new directory or select an unfinished trial.")
        print(f"Training {key}: {setting}", flush=True)
        scvi.settings.seed = seed
        trial = ad.AnnData(X=counts, obs=obs.copy(), var=var.copy(), layers={"counts": counts})
        scvi.model.SCVI.setup_anndata(trial, layer="counts", batch_key=setting.batch_key)
        model = scvi.model.SCVI(
            trial, n_layers=2, n_latent=setting.n_latent, gene_likelihood=setting.gene_likelihood
        )
        model.train(max_epochs=args.epochs, early_stopping=True, accelerator=args.accelerator, devices=1)
        latent = model.get_latent_representation()
        trial.obsm["latent"] = latent
        sc.pp.neighbors(trial, use_rep="latent", transformer="sklearn", random_state=seed)
        sc.tl.umap(trial, min_dist=0.3, random_state=seed)
        config = dict(asdict(setting), n_layers=2, seed=seed, max_epochs=args.epochs,
                      early_stopping=True, epochs_completed=len(model.history["elbo_train"]),
                      scvi_tools=scvi.__version__, torch=str(torch.__version__),
                      device=str(model.device))
        temporary = destination.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, cell_ids=trial.obs_names.to_numpy(dtype=str),
                            latent=latent, umap=trial.obsm["X_umap"], config=json.dumps(config))
        temporary.replace(destination)
        del trial, model


def plot_results(metadata, layouts, scores, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(len(layouts), 2, figsize=(15, 3.3 * len(layouts)), squeeze=False,
                             layout="constrained", gridspec_kw={"wspace": 0.12})
    for col, field in enumerate(("batch", "cell_type")):
        category = pd.Categorical(metadata[field])
        palette = plt.get_cmap("tab20" if len(category.categories) <= 20 else "gist_ncar")
        colors = palette(np.linspace(0, 1, len(category.categories)))
        for row, (label, xy) in enumerate(layouts.items()):
            ax = axes[row, col]
            ax.scatter(*xy.to_numpy().T, c=colors[category.codes], s=1, linewidths=0, rasterized=True)
            ax.set_title(f"{label} · {field.replace('_', ' ')}")
            ax.set(xticks=[], yticks=[], aspect="equal")
        handles = [
            Line2D([], [], marker="o", linestyle="none", color=color, label=name, markersize=4)
            for name, color in zip(category.categories, colors)
        ]
        axes[0, col].legend(handles=handles, loc="upper left", bbox_to_anchor=(1, 1),
                            fontsize=6, frameon=False, ncols=2 if len(handles) > 20 else 1)
    fig.savefig(output / "ablation_umap.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for ax, metric in zip(axes.flat, METRICS):
        series = scores[metric].iloc[::-1]
        ax.barh(series.index, series, color=["#245a87" if name == BASELINE.label else "#548d7d"
                                            for name in series.index])
        ax.set_xlim(min(0, series.min() - 0.08), 1.10)
        for i, value in enumerate(series):
            ax.annotate(f"{value:.3f}", (value, i), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8)
        ax.set_title(metric)
    fig.savefig(output / "ablation_metrics.png", dpi=200)
    plt.close(fig)


def report(args):
    import h5py
    import jax
    import numpy as np
    import pandas as pd

    part_b = part_b_dir()
    sys.path.insert(0, str(part_b))
    from evaluate import evaluate_embedding

    metadata = pd.read_csv(part_b / "metadata.csv", index_col="index")
    part_a = part_a_dir()
    annotations = pd.read_csv(part_a / "obs_metadata.csv", index_col=0)
    with h5py.File(part_a / "lung_atlas_processed_scvi.h5ad", "r") as baseline:
        obs = baseline["obs"]
        cell_ids = pd.Index(obs[obs.attrs["_index"]].asstr()[:])
        if (not cell_ids.equals(annotations.index) or not cell_ids.is_unique
                or not metadata.index.is_unique or set(cell_ids) != set(metadata.index)
                or not annotations.eq(metadata.loc[cell_ids, annotations.columns]).all().all()):
            raise ValueError("Part A and Part B cell IDs or annotations differ.")
        embeddings = {BASELINE.label: pd.DataFrame(baseline["obsm/X_scVI"][:], index=cell_ids)}
        layouts = {BASELINE.label: pd.DataFrame(baseline["obsm/X_umap_scVI"][:], index=cell_ids)}

    configs = [dict(asdict(BASELINE), n_layers=2, seed=0, max_epochs=246,
                    early_stopping=True, epochs_completed=246, scvi_tools="1.4.2",
                    source="Part A saved run")]
    for key, setting in VARIANTS.items():
        path = args.output / f"{key}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run the train command for {key}.")
        with np.load(path, allow_pickle=False) as trial:
            ids = pd.Index(trial["cell_ids"])
            if not ids.is_unique or set(ids) != set(metadata.index):
                raise ValueError(f"Invalid cell IDs in {path}.")
            config = json.loads(trial["config"].item())
            if any(config.get(field) != value for field, value in asdict(setting).items()):
                raise ValueError(f"Unexpected trial settings in {path}.")
            if trial["latent"].shape != (len(ids), setting.n_latent):
                raise ValueError(f"Unexpected latent shape in {path}.")
            if trial["umap"].shape != (len(ids), 2) or not np.isfinite(trial["umap"]).all():
                raise ValueError(f"Invalid UMAP coordinates in {path}.")
            configs.append(dict(config, source="Part C retraining"))
            embeddings[setting.label] = pd.DataFrame(trial["latent"], index=ids)
            layouts[setting.label] = pd.DataFrame(trial["umap"], index=ids)

    rows = []
    for label, frame in embeddings.items():
        row = evaluate_embedding(frame, metadata, label)
        print(row.to_string(), flush=True)
        rows.append(row)
        jax.clear_caches()
    scores = pd.concat(rows)
    deltas = scores[METRICS].subtract(scores.loc[BASELINE.label, METRICS], axis="columns")
    settings = pd.DataFrame(configs).rename(columns={"label": "Method"}).set_index("Method")
    scores.join(settings).join(deltas.add_prefix("Delta vs Part A / ")).to_csv(
        args.output / "ablation_scores.csv"
    )
    baselines = pd.read_csv(part_b / "scores.csv", index_col="Method")
    pd.concat([baselines.drop(index="scVI"), scores]).to_csv(args.output / "team_comparison.csv")
    plot_results(metadata, {label: xy.loc[metadata.index] for label, xy in layouts.items()},
                 scores, args.output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train")
    trainer.add_argument("--variant", action="append", choices=VARIANTS)
    trainer.add_argument("--epochs", type=int, default=246)
    trainer.add_argument("--accelerator", choices=["auto", "cpu", "gpu", "mps"], default="auto")
    commands.add_parser("report")
    args = parser.parse_args(argv)

    if args.command == "train":
        if args.epochs < 1:
            parser.error("--epochs must be positive")
        args.output.mkdir(parents=True, exist_ok=True)
        train(args)
    else:
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
        report(args)


NOTEBOOK_ARGS = ["train", "--accelerator", "gpu"]

if __name__ == "__main__":
    if "ipykernel" in sys.modules:
        main(NOTEBOOK_ARGS)
    else:
        main()
