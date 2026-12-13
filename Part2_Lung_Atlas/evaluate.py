"""Official scib-metrics evaluation on cell-ID-indexed embeddings."""
import numpy as np
import pandas as pd
from scib_metrics import nmi_ari_cluster_labels_kmeans, silhouette_batch, silhouette_label


def evaluate_embedding(embedding, metadata, name):
    """Score one embedding. Both DataFrames must be indexed by true cell ID."""
    for frame in (embedding, metadata):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame with a cell-ID index.")
        if frame.index.hasnans or not frame.index.is_unique:
            raise ValueError("Cell IDs must be unique and nonmissing.")
    if len(embedding) != len(metadata) or not metadata.index.isin(embedding.index).all():
        raise ValueError("The embedding and metadata must contain identical cell ID sets.")
    labels = metadata[["cell_type", "batch"]]
    if labels.isna().any().any():
        raise ValueError("Missing cell type or batch.")
    x = np.ascontiguousarray(embedding.loc[metadata.index].to_numpy(dtype=np.float32))
    if not np.isfinite(x).all() or x.shape[1] == 0:
        raise ValueError("Coordinates must be nonempty and finite.")
    cell_type = pd.Categorical(labels.cell_type).codes.astype(np.int32)
    batch = pd.Categorical(labels.batch).codes.astype(np.int32)
    if not 1 < len(np.unique(cell_type)) < len(x):
        raise ValueError("Need at least two types and at least one repeated type.")
    batch_asw = float(silhouette_batch(x, cell_type, batch, chunk_size=128))
    type_asw = float(silhouette_label(x, cell_type, chunk_size=128))
    clustering = nmi_ari_cluster_labels_kmeans(x, cell_type)
    row = {"Method": name, "Cells": len(x), "Dimensions": x.shape[1],
           "Batch ASW": batch_asw, "Cell-type ASW": type_asw,
           "ARI": float(clustering["ari"]), "NMI": float(clustering["nmi"])}
    if not np.isfinite(list(row.values())[1:]).all():
        raise ValueError("Official evaluation returned nonfinite values.")
    return pd.DataFrame([row]).set_index("Method")
