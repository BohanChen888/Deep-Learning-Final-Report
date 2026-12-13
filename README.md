Removing Batch Effects from a Lung Cell Atlas with scVI

Overview
We compared PCA, Harmony, and scVI on human lung single-cell RNA sequencing data. We asked how well each method mixed cells from different batches while keeping cell types distinct.

Dataset
The scIB lung atlas contains 32,472 cells from 16 batches, with 17 annotated cell types and 2,000 selected genes. The input file is included in the project and is also available from scvi-tools.
https://exampledata.scverse.org/scvi-tools/lung_atlas_preprocessed.h5ad

Project Structure
Part A: partA_scvi_lung_atlas_1213.ipynb prepares the data and trains scVI.
Part B: run_scores.py compares the saved PCA, Harmony, and scVI embeddings.
Part C: run_ablation.py trains and evaluates three scVI variants.

Requirements
Run all commands from the root of a working copy. Parts A and B write to the same paths as the saved results.

Use a Python 3.11 environment for training.
python -m pip install -r PartC_Ablation/PartC_Ablation/requirements-train.txt jupyterlab scikit-misc

Use a separate Python 3.12 environment for evaluation.
python -m pip install -r Part2_Lung_Atlas/requirements.txt

How to Run
1. Open the Part A notebook in the training environment. Set DATA_PATH to the local lung_atlas_preprocessed.h5ad, skip the Colab install cell, and run through the save step.
jupyter lab partA_scvi_lung_atlas_1213.ipynb

2. In the evaluation environment, score the three saved embeddings.
python Part2_Lung_Atlas/run_scores.py

3. In the training environment, train the ablations in a fresh output directory. The saved runs used a CUDA GPU.
python PartC_Ablation/PartC_Ablation/run_ablation.py --output ablation_rerun train

Switch to the evaluation environment and score the trials from the same directory.
python PartC_Ablation/PartC_Ablation/run_ablation.py --output ablation_rerun report

Results
Among the three main methods, Harmony scored highest for batch mixing and cell-type separation. Reducing scVI from 30 to 10 latent dimensions improved its adjusted Rand index but reduced batch mixing. Removing batch conditioning gave scVI its lowest batch-mixing score.

Contributors
Xiaoxuan Hou — Data preparation and scVI training.
Zheshuo Zhang — Baseline methods and evaluation.
Bohan Chen — Ablation study.
