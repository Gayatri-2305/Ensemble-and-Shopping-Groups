# Week 05 — Ensemble and Shopping Groups

## Purpose and limitations

This project compares a decision tree, random forest, AdaBoost and gradient boosting on the labeled Iris dataset using stratified 5-fold development validation. Separately, it explores groups in 30 generated fictional shopping observations using K-means, hierarchical clustering and DBSCAN. It also records a PCA representation.

The shopping rows are synthetic, not real customer records. Cluster IDs are arbitrary labels and do not prove customer types or business segments. The data has only two designed features, so the discovered structure may not generalize to real retail behavior. The tree-versus-forest training reference is descriptive only; use the cross-validation report for model comparison.

## Data provenance and parameters

- Iris: built-in dataset bundled with scikit-learn; no download.
- Shopping data: generated locally by this project using NumPy's random generator, seed `42`, with 30 two-feature observations.
- Classification: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- K-means: `n_clusters=3`, `n_init=20`, `random_state=42`.
- Hierarchical: Ward linkage, `n_clusters=3`.
- DBSCAN: base `eps=0.55`, `min_samples=4`; controlled variation `eps=0.75`.

## Environment setup (Windows / VS Code)

1. Open this `week-05-ensemble-shopping-groups` folder in VS Code.
2. Open **Terminal → New Terminal**.
3. Create a virtual environment:

   ```powershell
   py -m venv .venv
   ```

4. Activate it in PowerShell:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, use Command Prompt terminal and run:

   ```cmd
   .venv\Scripts\activate.bat
   ```

5. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

## Execution order

From the project root, run:

```powershell
python src/run_week05.py
```

A successful run prints a completion message and creates/refreshes the files in `outputs/`. The supplied `outputs/` directory contains the actual results from the initial successful run. Running the script again reproduces the experiment with the same seed.

## Output files

- `outputs/classification_metrics.csv` — separate supervised model comparison (mean and standard deviation of accuracy and macro-F1).
- `outputs/tree_vs_forest_iris_training_reference.csv` — tree and forest training-reference comparison; not a held-out score.
- `outputs/clustering_summary.csv` — parameters, cluster counts, DBSCAN noise counts and silhouette scores.
- `outputs/cluster_assignments_and_pca.csv` — each synthetic row's labels and PCA coordinates.
- `outputs/kmeans_centroids_original_units.csv` — K-means centroids converted back to visits and spending units.
- `outputs/shopping_data.csv` — generated input data.
- `outputs/test_report.csv` — case identifier, expected behavior, actual behavior and result.
- `outputs/run_summary.txt` — readable run summary.
- `outputs/*.png` — cluster, PCA and classification plots.

## Observations from the recorded run

Use the numeric values in the CSV files as the authoritative actual results. Compare the DBSCAN noise counts at `eps=0.55` and `eps=0.75`: increasing `eps` allows points to have more neighbors and can reduce the number marked as noise or merge nearby groups. K-means and hierarchical clustering are required to assign every point to one of the requested three groups, while DBSCAN can leave points as noise (`-1`).

## Boundary case and limitation

The two DBSCAN settings are the controlled parameter-variation case. A DBSCAN label of `-1` means the point was not assigned to a density-connected cluster under the chosen parameters; it is not a separate customer category. Cluster labels from different algorithms cannot be compared by their numeric IDs because those IDs are arbitrary.

## Sheet 3 walkthrough note

The prompt explains that the Sheet 3 walkthrough sample is in the course sheet, but its actual code/input is not included in this chat. This folder implements the independent Sheet 5 practical using the supplied requirements and does not claim to reproduce unseen Sheet 3 code. If your instructor requires that exact walkthrough, add the Sheet 3 sample as a separate file and document its run.

## Reproducibility

All random operations use seed `42`. Data generation is local and deterministic for the listed dependency versions. If library versions differ, small floating-point or model-score differences may occur.
