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

