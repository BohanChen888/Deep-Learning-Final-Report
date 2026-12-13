# For the optional baseline refit, use Python 3.12 with harmonypy==0.0.10,
# numpy==1.26.4, pandas==2.2.2, scipy==1.13.1 and scikit-learn==1.5.1.
from pathlib import Path
import numpy as np
import pandas as pd
from harmonypy import run_harmony
from threadpoolctl import threadpool_limits

root = Path(__file__).resolve().parent
meta = pd.read_csv(root / "metadata.csv", index_col="index")
with np.load(root / "embeddings.npz", allow_pickle=False) as data:
    ids = pd.Index(data["cell_ids"])
    assert ids.is_unique and meta.index.equals(ids)
    with threadpool_limits(limits=3):
        result = run_harmony(data["pca"], meta, ["batch"], random_state=0)
    np.savez_compressed(root / "refit_harmony.npz", cell_ids=data["cell_ids"],
                        harmony=result.Z_corr.T)
