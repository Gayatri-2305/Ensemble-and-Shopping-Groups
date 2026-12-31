# Short implementation plan

- **Inputs:** the built-in Iris dataset (150 labeled rows, four numeric features) and 30 generated fictional shopping observations with visits/month and monthly spending.
- **Expected outputs:** four-model stratified cross-validation metrics; tree-versus-forest reference metrics; three clustering label sets; DBSCAN noise counts; PCA coordinates; original-unit K-means centroids; plots and a test report.
- **Order:** create output folder → evaluate classifiers → generate shopping data with seed 42 → standardize features → run K-means, Ward hierarchical clustering and DBSCAN → vary DBSCAN `eps` → compute PCA → save reports and plots → run behavior checks.
- **Dependencies:** Python 3.10+; NumPy, pandas, Matplotlib and scikit-learn. No external data download is required.
