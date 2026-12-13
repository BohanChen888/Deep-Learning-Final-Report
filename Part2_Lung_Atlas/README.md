# Lung Atlas | Part 2

Open **Part2_Report.pdf** for the one-page team report and **Part2_Slides.pdf** for the two presentation slides. Use **scores.csv** for the group results. The updated scores supersede the previous CPU table.

Harmony changed batch ASW from 0.892 to 0.904. The highest cell-type ASW was PCA + Harmony (0.552). The highest ARI was scVI (0.437) and the highest NMI was PCA (0.658).

## Reproduction
Use Python 3.12 in a clean virtual environment. From this folder run:

```bash
python -m pip install -r requirements.txt
python run_scores.py
```

The environment file records the installed scoring dependencies. The bundled NPZ stores all three embeddings and their cell IDs. No model training is required. An optional notebook viewer can open Part2_Analysis.ipynb. The separate Harmony refit script documents how to recreate the corrected baseline using the earlier Python environment.

## Teammate handoff
Use evaluate_embedding(embedding, metadata, name) from evaluate.py. Supply DataFrames indexed by cell ID. All four scores use official scib-metrics.

## Speaking notes
**Slide 1.** We compared PCA, Harmony, and scVI on the same cells. Harmony starts with the same coordinates as PCA. We scored batch mixing within each known cell type and checked whether clusters agreed with the annotations.

**Slide 2.** Harmony changed batch ASW from 0.892 to 0.904. The highest cell-type ASW was PCA + Harmony (0.552). The highest ARI was scVI (0.437) and the highest NMI was PCA (0.658). These metrics answer different questions, and small numerical differences apply to this particular atlas.
