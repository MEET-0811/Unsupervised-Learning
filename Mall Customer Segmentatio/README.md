# Mall Customer Segmentation: K-Means, Hierarchical Clustering & DBSCAN

**Practical Report 1 (PR 1) · Unsupervised Learning · Red & White Skill Education**
**Author:** _Your Name_ · **GRID:** _Your GRID_

## Dataset
Mall Customer Segmentation Data (Kaggle): 200 anonymised customers, 5 columns (CustomerID, Gender, Age, Annual Income, Spending Score). License: CC0 Public Domain.
https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python

## Video
> Paste your Google Drive (Anyone with link can view) or YouTube (Unlisted) link here:
> **https://REPLACE-WITH-YOUR-VIDEO-LINK**

File name: `UL_PR1_YourName_GRID.mp4`

## Repository contents
| File / folder | Description |
|---|---|
| `UL_PR1.ipynb` | Full notebook (7 tasks), executed top to bottom |
| `UL_PR1.html` | HTML export of the executed notebook |
| `Mall_Customers.csv` | Dataset |
| `screenshots/` | Key plots saved by the notebook |
| `requirements.txt` | Pinned dependencies |

## Preprocessing
`CustomerID` dropped; columns renamed to `Gender`, `Age`, `Annual_Income`, `Spending_Score`; Gender encoded with `LabelEncoder` (Female = 0, Male = 1); Age, Annual_Income and Spending_Score standardised with `StandardScaler`. Clustering uses the 2-feature subset **Annual_Income + Spending_Score** (`df_2f`).

## Algorithms

### 1. K-Means
Elbow method and silhouette scores (k = 2-10) both point to **k = 5** (silhouette about 0.555). Final model: `KMeans(n_clusters=5, random_state=42, n_init=10)`.

| Elbow method | Silhouette scores | K-Means clusters |
|---|---|---|
| ![Elbow](screenshots/04_elbow_method.png) | ![Silhouette](screenshots/05_silhouette_scores.png) | ![K-Means](screenshots/06_kmeans_clusters.png) |

*Elbow bends at k = 5; the silhouette peaks at k = 5; clusters shown with centroids marked as black X.*

### 2. Agglomerative Hierarchical Clustering (Ward linkage)
The dendrogram's longest uninterrupted vertical gap gives **5 clusters**. Results match K-Means for 98% of customers.

| Dendrogram | Hierarchical clusters | K-Means vs Hierarchical |
|---|---|---|
| ![Dendrogram](screenshots/07_dendrogram.png) | ![Hierarchical](screenshots/08_hierarchical_clusters.png) | ![Comparison](screenshots/09_kmeans_vs_hierarchical.png) |

### 3. DBSCAN
`eps` guided by the 4-NN distance plot (knee about 0.31) and a grid search over `eps` x `min_samples`; the chosen setting (`eps = 0.4`, `min_samples = 6`) gives 4 clusters with 19 noise points (9.5%).

| 4-NN distance plot | DBSCAN clusters (noise = black x) |
|---|---|
| ![k-distance](screenshots/10_knn_distance_plot.png) | ![DBSCAN](screenshots/11_dbscan_clusters.png) |

## Algorithm comparison
![Three-panel comparison](screenshots/12_three_panel_comparison.png)

| Algorithm | Clusters | Noise | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---|---|---|---|---|
| K-Means | 5 | 0 | 0.555 | 0.572 | 248.6 |
| Hierarchical (Ward) | 5 | 0 | 0.554 | 0.578 | 244.4 |
| DBSCAN (noise excluded) | 4 | 19 | 0.490 | 0.578 | 152.7 |

## Key findings and business insights
Five customer segments emerge: High Income / High Spenders, High Income / Low Spenders, Average Income / Average Spenders, Low Income / High Spenders and Low Income / Low Spenders. The notebook gives one targeted marketing action per segment. **K-Means is recommended for deployment** (most interpretable); hierarchical clustering suits management presentations (dendrogram); DBSCAN is useful for outlier flagging but merges two of the segments on this data.

## EDA highlights
![Distributions](screenshots/01_univariate_distributions.png)
![Pairplot](screenshots/02_pairplot.png)
![Correlation heatmap](screenshots/03_correlation_heatmap.png)

## Tools used
Python 3, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, SciPy, Jupyter.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook UL_PR1.ipynb   # Kernel > Restart & Run All
```
