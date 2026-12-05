<div align="center">

![Customer Segmentation banner](images/banner.png)

![Python](https://img.shields.io/badge/Python-3.9%2B-2563eb?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-clustering-0d9488?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebook-f59e0b?logo=jupyter&logoColor=white)
![Algorithms](https://img.shields.io/badge/algorithms-K--Means%20%7C%20Hierarchical%20%7C%20DBSCAN-e11d48)
![Dataset](https://img.shields.io/badge/dataset-Online%20Retail%20II-0f1c3f)

**Group customers into meaningful segments so every segment gets the right offer, not the same email.**

</div>

> **TODO before submitting:** fill in every line marked `TODO`, then delete this note.

---

## Table of contents

1. [The business problem](#1-the-business-problem)
2. [Project at a glance](#2-project-at-a-glance)
3. [Dataset](#3-dataset)
4. [What is RFM and why use it?](#4-what-is-rfm-and-why-use-it)
5. [Step-by-step: what the notebook does and why](#5-step-by-step-what-the-notebook-does-and-why)
6. [The three clustering algorithms explained simply](#6-the-three-clustering-algorithms-explained-simply)
7. [How the algorithms are compared](#7-how-the-algorithms-are-compared)
8. [Results](#8-results)
9. [Customer personas and marketing actions](#9-customer-personas-and-marketing-actions)
10. [Deployment: scoring a new customer](#10-deployment-scoring-a-new-customer)
11. [Repository structure](#11-repository-structure)
12. [How to run this project](#12-how-to-run-this-project)
13. [Video walkthrough](#13-video-walkthrough)
14. [Key learnings](#14-key-learnings)
15. [Limitations and future work](#15-limitations-and-future-work)
16. [Author](#16-author)

---

## 1. The business problem

An Indian e-commerce company (similar to Flipkart or Meesho) currently sends the **same promotional email to all 500,000+ customers**. That causes two problems:

- **Wasted offers:** a loyal, high-spending customer and someone who bought once a year ago receive the identical message.
- **Email fatigue:** irrelevant emails push people to ignore or unsubscribe, which lowers conversion rates.

**The goal:** use *unsupervised learning* (no labels, no "right answers" given) to discover natural groups of customers from their purchase behaviour, then describe each group in business language so marketing can target it.

---

## 2. Project at a glance

![Project pipeline](images/pipeline.png)

| | |
|---|---|
| **Input** | Raw transaction rows (invoice, product, quantity, price, date, customer, country) |
| **Features** | Recency, Frequency, Monetary (RFM), one row per customer |
| **Models** | K-Means, Agglomerative Hierarchical Clustering, DBSCAN |
| **Evaluation** | Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Index, K-Means stability check |
| **Output** | Named customer segments, a saved model, and a `predict_segment()` function |
| **Tools** | Python, pandas, NumPy, scikit-learn, SciPy, Matplotlib, Seaborn, joblib |

---

## 3. Dataset

- **Name:** Online Retail II
- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (Kaggle mirror: [mashlyn/online-retail-ii-uci](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci))
- **What it is:** real transactions of a UK-based online gift retailer, roughly 1 million rows, 2009-2011
- **Columns:** `InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`

> The data file is **not included** in this repository because of its size. Download `online_retail_II.xlsx` (or the CSV) and place it next to the notebook.

### Cleaning rules applied

| Rule | Why |
|---|---|
| Keep only `Country == "United Kingdom"` | Reduces noise from small, very different overseas markets |
| Drop rows with null `CustomerID` | We cannot build per-customer features without an ID |
| Drop `Quantity <= 0` (returns and cancellations, invoices starting with `C`) | These are not purchases |
| Drop `UnitPrice <= 0` | Free items and data errors would distort spend |
| Create `TotalPrice = Quantity x UnitPrice` | Needed for the Monetary feature |

TODO: add your numbers, e.g. "62,000 rows removed, 3,9xx unique customers remain after cleaning".

---

## 4. What is RFM and why use it?

![RFM explained](images/rfm_explained.png)

RFM is a classic marketing technique that summarises a customer's whole history with three numbers. It works well for clustering because:

- It turns thousands of transaction rows into **one compact row per customer**.
- All three numbers are directly meaningful to marketers (when, how often, how much).
- It only needs data that every retailer already has.

**Reference date:** Recency is measured against **2011-12-31**, so a customer who last bought on 2011-12-01 has Recency = 30 days.

---

## 5. Step-by-step: what the notebook does and why

### Step 1: Load, clean and explore (EDA)
Loads the data, applies the cleaning rules above, and explores it with histograms (log-scaled because spend and quantity are heavily skewed), a top-10-countries chart, monthly transaction counts (to look for seasonality), and a **Pareto (80/20) check** on revenue.

### Step 2: RFM feature engineering and preprocessing
| Sub-step | What happens | Why it matters |
|---|---|---|
| Build the RFM table | Group by `CustomerID` and compute R, F, M | One row per customer |
| Handle outliers | Cap each feature at **Q3 + 3 x IQR** (winsorisation, no rows dropped) | A handful of giant buyers would otherwise dominate the distance calculations |
| Transform skew | Apply `log1p` to Frequency and Monetary | These are strongly right-skewed; clustering works better on more symmetrical data |
| Scale | `StandardScaler` on Recency, Frequency_log, Monetary_log | K-Means, hierarchical clustering and DBSCAN all use distances, so a feature measured in thousands would drown out one measured in single digits |

> **Golden rule of this project:** never cluster on raw RFM values, always scale first.

### Step 3: K-Means
Tries k = 2 to 10, then picks k using **two** tools together: the **elbow curve** (inertia) and the **silhouette score**. The final model is trained with `k-means++` initialisation, then each cluster is profiled using the *original* (unscaled) RFM averages so the numbers make business sense.

### Step 4: Agglomerative hierarchical clustering
Builds a **dendrogram** (Ward linkage) and cuts it at a chosen height to decide the number of clusters. Then compares three linkage methods (Ward, complete, average) with the silhouette score and compares the result with K-Means.

### Step 5: DBSCAN
Chooses `eps` from a **k-nearest-neighbour distance plot** (look for the elbow), then runs a grid search over `eps` and `min_samples`. Points that fit no dense region are labelled **noise (-1)**, and those customers are analysed separately because they are often extreme VIPs.

### Step 6: Compare algorithms and write the business recommendation
Puts all three algorithms in one metrics table, checks K-Means **stability** across five random seeds, and turns the findings into a recommendation for the Marketing Director.

### Step 7: Save and deploy
Saves the scaler and model with `joblib` and wraps preprocessing and prediction in a single `predict_segment()` function.

---

## 6. The three clustering algorithms explained simply

![Algorithm cheat sheet](images/algorithms_cheatsheet.png)

**K-Means** places `k` centre points and assigns every customer to the nearest centre, then moves the centres and repeats until nothing changes. Fast and easy to explain, but you must choose `k` and it prefers round, similar-sized groups.

**Agglomerative Hierarchical Clustering** starts with every customer as their own group and repeatedly merges the two closest groups, producing a tree (the dendrogram). The linkage rule decides what "closest" means:

| Linkage | Behaviour |
|---|---|
| **Ward** | Merges to keep clusters compact, similar to K-Means (usually equal-sized clusters) |
| **Complete** | Uses the farthest points, tends to produce unequal clusters |
| **Average** | In between the two |

**DBSCAN** looks for dense regions. A point is a *core point* if at least `min_samples` points lie within distance `eps`. Dense regions become clusters, and anything left over is **noise**. You do not choose the number of clusters, but `eps` and `min_samples` matter a lot.

---

## 7. How the algorithms are compared

![Metrics guide](images/metrics_guide.png)

Because there are no true labels, we use three **internal** metrics (they judge the clusters using only the data itself):

| Metric | Range | Better when |
|---|---|---|
| Silhouette Score | -1 to +1 | Higher |
| Davies-Bouldin Index | 0 to infinity | Lower |
| Calinski-Harabasz Index | 0 to infinity | Higher |

Two important caveats:

- For DBSCAN the metrics are computed **without the noise points**, so they are not a perfectly fair comparison.
- A good score does not automatically mean a *useful* segmentation. The final choice also considers stability, interpretability and whether a model can score new customers (only K-Means can).

---

## 8. Results

> The figures below are saved automatically into the `images/` folder when you run the notebook. Run it once, then they appear here.

### Exploratory analysis

| Monthly transactions | Pareto (80/20) curve |
|---|---|
| ![Monthly transactions](images/monthly_transactions.png) | ![Pareto curve](images/pareto_curve.png) |

TODO: one or two sentences each (which months spike, and what share of revenue the top 20% of customers produce).

### K-Means

![Elbow and silhouette](images/elbow_silhouette.png)

TODO: which k did you choose and why (elbow location, best silhouette, business usefulness)?

| 2-D view | 3-D view |
|---|---|
| ![K-Means 2D](images/kmeans_recency_monetary.png) | ![K-Means 3D](images/kmeans_3d.png) |

### Agglomerative hierarchical clustering

| Dendrogram with cut line | Clusters |
|---|---|
| ![Dendrogram](images/dendrogram.png) | ![Agglomerative clusters](images/agglomerative_recency_monetary.png) |

TODO: where did you cut the dendrogram and which linkage did best?

### DBSCAN

| k-NN distance plot (choosing eps) | Hyperparameter grid |
|---|---|
| ![k-NN distance](images/knn_distance.png) | ![DBSCAN heatmap](images/dbscan_heatmap.png) |

| 2-D view (noise in grey) | 3-D view (noise in grey) |
|---|---|
| ![DBSCAN 2D](images/dbscan_recency_monetary.png) | ![DBSCAN 3D](images/dbscan_3d.png) |

TODO: what kind of customers did DBSCAN label as noise?

### Algorithm comparison table

TODO: paste your Step 6.1 table here.

| Algorithm | Hyperparameters | Clusters | Silhouette | Davies-Bouldin | Calinski-Harabasz | Noise % |
|---|---|---|---|---|---|---|
| K-Means | TODO | TODO | TODO | TODO | TODO | 0% |
| Agglomerative | TODO | TODO | TODO | TODO | TODO | 0% |
| DBSCAN | TODO | TODO | TODO | TODO | TODO | TODO |

**Winner and reasoning:** TODO (which algorithm you recommend deploying and why).

**K-Means stability (5 random seeds):** TODO (mean and standard deviation of the silhouette score).

---

## 9. Customer personas and marketing actions

TODO: one row per cluster from your final model. Example of the *format* (replace with your own findings):

| Cluster | Persona | RFM profile | Marketing action |
|---|---|---|---|
| TODO | *e.g. Champions* | *low Recency, high Frequency, high Monetary* | *Invite to an exclusive loyalty programme* |
| TODO | *e.g. At-Risk Customers* | *high Recency, previously high spend* | *20% discount coupon with a 7-day expiry* |
| TODO | | | |
| TODO | | | |

**Extra data that would improve segmentation:** TODO (e.g. product categories, return rate, channel, discount sensitivity, demographics).

---

## 10. Deployment: scoring a new customer

The trained scaler and model are saved with `joblib`, and `predict_segment()` applies the **same** preprocessing used in training (outlier cap, then `log1p`, then scaling) before predicting.

```python
import joblib
import numpy as np
import pandas as pd

scaler = joblib.load("rfm_scaler.pkl")
model = joblib.load("customer_segmentation_model.pkl")
prep = joblib.load("rfm_preprocessing.pkl")   # outlier caps + persona names

def predict_segment(recency, frequency, monetary):
    r = min(recency, prep["caps"]["Recency"])
    f = min(frequency, prep["caps"]["Frequency"])
    m = min(monetary, prep["caps"]["Monetary"])
    x = pd.DataFrame([[r, np.log1p(f), np.log1p(m)]], columns=prep["features"])
    cluster = int(model.predict(scaler.transform(x))[0])
    return {"cluster": cluster, "persona": prep["personas"].get(cluster, f"Cluster {cluster}")}

# A customer who last bought 5 days ago, placed 40 orders and spent 25,000
print(predict_segment(recency=5, frequency=40, monetary=25000))
```

Only K-Means can score new customers, because DBSCAN and Agglomerative Clustering have no `predict()` method.

---

## 11. Repository structure

```
customer-segmentation-unsupervised-learning/
|
|-- CustomerSegmentation_UnsupervisedLearning.ipynb   # fully executed notebook
|-- rfm_scaler.pkl                                    # saved StandardScaler
|-- customer_segmentation_model.pkl                   # saved K-Means model
|-- rfm_preprocessing.pkl                             # outlier caps + persona names
|-- summary_report.md                                 # algorithm comparison + personas
|-- requirements.txt                                  # Python dependencies
|-- README.md                                         # this file
|
`-- images/                                           # banner, diagrams and result plots
```

---

## 12. How to run this project

**Prerequisites:** Python 3.9 or newer.

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/customer-segmentation-unsupervised-learning.git
cd customer-segmentation-unsupervised-learning

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the dataset (UCI or Kaggle link above) into this folder

# 5. Open the notebook and run every cell
jupyter notebook CustomerSegmentation_UnsupervisedLearning.ipynb
```

If your data file is named differently, change `DATA_PATH` in Step 1.1. The notebook accepts both the `.xlsx` and the `.csv` version.

**Troubleshooting**

| Problem | Fix |
|---|---|
| `FileNotFoundError` for the dataset | Put the file in the same folder as the notebook or fix `DATA_PATH` |
| Reading the `.xlsx` is slow | Normal (about a million rows over two sheets); the CSV version loads faster |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again |

---

## 13. Video walkthrough

TODO: paste your link (Google Drive set to "anyone with the link can view", or an Unlisted YouTube video).

[Watch the video walkthrough](PASTE_VIDEO_URL_HERE)

The video shows the notebook and clustering plots on screen with a face-cam overlay, and covers the EDA findings, the clustering choices and the business interpretation.

---

## 14. Key learnings

- **Feature engineering matters more than the algorithm.** Turning raw transactions into RFM features is what makes segmentation possible.
- **Skewed data needs care.** Outlier capping, a log transform and scaling are essential before any distance-based clustering.
- **There is no single "correct" k.** The elbow curve, silhouette score and business usefulness have to be weighed together.
- **Different algorithms see different structure.** K-Means gives balanced groups, hierarchical clustering shows how groups relate, and DBSCAN highlights outliers.
- **Internal metrics are a guide, not the truth.** The best-scoring clustering is not always the most useful one.
- TODO: add one or two learnings in your own words.

---

## 15. Limitations and future work

- RFM ignores *what* customers buy, so product-category features could sharpen the segments.
- Data is from a UK retailer in 2009-2011, so behaviour may differ for Indian e-commerce today.
- Segments are static: a customer's segment should be refreshed regularly (for example monthly).
- Possible next steps: real-time scoring through an API, semi-supervised refinement using campaign response data, and A/B testing offers per segment.

---

## 16. Author

**TODO: MEET DODIYA** | Grid ID: 12062 | [GitHub](https://github.com/MEET-0811) | [LinkedIn](https://www.linkedin.com/in/meet-dodiya-1031a6402/)

<div align="center">

If this project helped you, consider giving it a star.

</div>
