"""
Week 05: Ensemble comparison and fictional shopping groups.
Run from the project root: python src/run_week05.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
SEED = 42

# Part A: compare supervised models using development folds.
iris = load_iris()
X, y = iris.data, iris.target
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
models = {
    "Decision Tree": DecisionTreeClassifier(max_depth=3, random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=150, random_state=SEED),
    "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=SEED),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=SEED),
}
metrics = []
for name, model in models.items():
    scores = cross_validate(model, X, y, cv=cv,
                            scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"})
    metrics.append({
        "model": name,
        "accuracy_mean": scores["test_accuracy"].mean(),
        "accuracy_std": scores["test_accuracy"].std(),
        "macro_f1_mean": scores["test_f1_macro"].mean(),
        "macro_f1_std": scores["test_f1_macro"].std(),
        "cv": "Stratified 5-fold",
    })
metrics_df = pd.DataFrame(metrics)
metrics_df.to_csv(OUT / "classification_metrics.csv", index=False)

# Separate tree-versus-forest reference fit on all iris rows (training metrics only).
tree = DecisionTreeClassifier(max_depth=3, random_state=SEED).fit(X, y)
forest = RandomForestClassifier(n_estimators=150, random_state=SEED).fit(X, y)
reference = []
for name, model in [("Decision Tree", tree), ("Random Forest", forest)]:
    pred = model.predict(X)
    reference.append({"model": name, "training_accuracy": accuracy_score(y, pred),
                      "training_macro_f1": f1_score(y, pred, average="macro")})
pd.DataFrame(reference).to_csv(OUT / "tree_vs_forest_iris_training_reference.csv", index=False)

# Part B: reproducible synthetic shopping data (30 rows, two features).
rng = np.random.default_rng(SEED)
shopping = np.vstack([
    rng.normal([2.0, 25.0], [0.55, 5.0], (10, 2)),
    rng.normal([6.0, 70.0], [0.65, 7.0], (10, 2)),
    rng.normal([10.0, 42.0], [0.7, 6.0], (8, 2)),
    np.array([[14.0, 95.0], [0.2, 90.0]])
])
data = pd.DataFrame(shopping, columns=["visits_per_month", "monthly_spending"])
data.insert(0, "customer_id", np.arange(1, 31))
data.to_csv(OUT / "shopping_data.csv", index=False)

scaler = StandardScaler()
scaled = scaler.fit_transform(shopping)
kmeans = KMeans(n_clusters=3, n_init=20, random_state=SEED)
kmeans_labels = kmeans.fit_predict(scaled)
hier_labels = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(scaled)
dbscan_labels = DBSCAN(eps=0.55, min_samples=4).fit_predict(scaled)
dbscan_varied = DBSCAN(eps=0.75, min_samples=4).fit_predict(scaled)
pca_coords = PCA(n_components=2, random_state=SEED).fit_transform(scaled)

def silhouette_without_noise(labels):
    mask = labels != -1
    unique = set(labels[mask])
    if len(unique) < 2 or mask.sum() <= len(unique):
        return np.nan
    return silhouette_score(scaled[mask], labels[mask])

def cluster_count(labels):
    return len(set(labels) - ({-1} if -1 in labels else set()))

cluster_rows = []
for name, labels, params in [
    ("K-means", kmeans_labels, "n_clusters=3, n_init=20, seed=42"),
    ("Hierarchical (Ward)", hier_labels, "n_clusters=3, linkage=ward"),
    ("DBSCAN (base)", dbscan_labels, "eps=0.55, min_samples=4"),
    ("DBSCAN (variation)", dbscan_varied, "eps=0.75, min_samples=4"),
]:
    cluster_rows.append({"method": name, "parameters": params,
                         "clusters": cluster_count(labels),
                         "noise_points": int((labels == -1).sum()),
                         "silhouette": silhouette_without_noise(labels)})
pd.DataFrame(cluster_rows).to_csv(OUT / "clustering_summary.csv", index=False)

assignments = data.copy()
assignments["kmeans_cluster"] = kmeans_labels
assignments["hierarchical_cluster"] = hier_labels
assignments["dbscan_cluster"] = dbscan_labels
assignments["pca_1"] = pca_coords[:, 0]
assignments["pca_2"] = pca_coords[:, 1]
assignments.to_csv(OUT / "cluster_assignments_and_pca.csv", index=False)

centroids = scaler.inverse_transform(kmeans.cluster_centers_)
pd.DataFrame(centroids, columns=["visits_per_month", "monthly_spending"]).assign(
    cluster_id=np.arange(3)).to_csv(OUT / "kmeans_centroids_original_units.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
for ax, (title, labels) in zip(axes, [
    ("K-means", kmeans_labels), ("Hierarchical", hier_labels), ("DBSCAN", dbscan_labels)
]):
    ax.scatter(shopping[:, 0], shopping[:, 1], c=labels, cmap="tab10",
               s=55, edgecolor="black", linewidth=0.4)
    ax.set(title=title, xlabel="Visits per month", ylabel="Monthly spending")
fig.suptitle("Shopping groups (synthetic data, seed=42)")
fig.tight_layout()
fig.savefig(OUT / "shopping_clusters.png", dpi=160, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(pca_coords[:, 0], pca_coords[:, 1], c=kmeans_labels, cmap="tab10",
           s=60, edgecolor="black", linewidth=0.4)
ax.set(title="PCA representation of scaled shopping data",
       xlabel="Principal component 1", ylabel="Principal component 2")
fig.tight_layout()
fig.savefig(OUT / "shopping_pca.png", dpi=160, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(metrics_df["model"], metrics_df["accuracy_mean"])
ax.set(ylim=(0, 1.05), ylabel="Mean validation accuracy",
       title="Iris: stratified 5-fold comparison")
ax.tick_params(axis="x", rotation=18)
fig.tight_layout()
fig.savefig(OUT / "classification_accuracy.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# Lightweight behavior checks; actual values are written to the test report.
tests = [
    ("T01", "30 synthetic rows, two features", len(shopping) == 30 and shopping.shape == (30, 2),
     f"shape={shopping.shape}"),
    ("T02", "K-means produces one label per row and 3 clusters",
     len(kmeans_labels) == 30 and len(set(kmeans_labels)) == 3,
     f"labels={len(kmeans_labels)}, clusters={len(set(kmeans_labels))}"),
    ("T03", "DBSCAN returns one label per row and noise count is measurable",
     len(dbscan_labels) == 30, f"labels={len(dbscan_labels)}, noise={(dbscan_labels == -1).sum()}"),
    ("T04", "PCA output has shape (30, 2)", pca_coords.shape == (30, 2), f"shape={pca_coords.shape}"),
    ("T05", "Four CV model scores are finite and between 0 and 1",
     len(metrics_df) == 4 and np.isfinite(metrics_df.accuracy_mean).all()
     and metrics_df.accuracy_mean.between(0, 1).all(),
     f"accuracy={metrics_df.accuracy_mean.round(3).tolist()}"),
    ("T06", "DBSCAN eps variation is recorded",
     len(dbscan_varied) == 30,
     f"noise eps=.55: {(dbscan_labels == -1).sum()}, eps=.75: {(dbscan_varied == -1).sum()}"),
]
test_df = pd.DataFrame([
    {"case_id": cid, "input": desc, "expected_behavior": "Property described in input",
     "actual_behavior": actual, "result": "PASS" if passed else "FAIL"}
    for cid, desc, passed, actual in tests
])
test_df.to_csv(OUT / "test_report.csv", index=False)

best = metrics_df.loc[metrics_df.accuracy_mean.idxmax()]
with (OUT / "run_summary.txt").open("w", encoding="utf-8") as f:
    f.write("WEEK 05 - ACTUAL RUN SUMMARY\\n")
    f.write(f"Seed: {SEED}\\nShopping data shape: {shopping.shape}\\n\\n")
    f.write("CLASSIFICATION METRICS\\n" + metrics_df.to_string(index=False) + "\\n\\n")
    f.write("CLUSTERING SUMMARY\\n" + pd.DataFrame(cluster_rows).to_string(index=False) + "\\n")
    f.write(f"\\nBest mean CV accuracy: {best['model']} ({best['accuracy_mean']:.3f})\\n")
    f.write(f"DBSCAN noise eps=.55: {(dbscan_labels == -1).sum()}\\n")
    f.write(f"DBSCAN noise eps=.75: {(dbscan_varied == -1).sum()}\\n")
print("Completed. See outputs/ for CSV reports, plots, and run_summary.txt.")
