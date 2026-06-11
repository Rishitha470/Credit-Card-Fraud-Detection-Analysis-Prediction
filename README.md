# Credit Card Fraud Detection — Analysis & Interactive Dashboard

Analyzing 284,807 real credit card transactions to identify fraud patterns, built an interactive Dash dashboard to explore the data, and trained a machine learning model to classify fraudulent transactions.

**Dataset:** [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)  
**Course:** DA2402 — Data Curation and Visualization, IIT Madras

---

## The Problem

The dataset has a severe class imbalance — only 492 out of 284,807 transactions (0.17%) are fraudulent. This makes the problem harder than typical classification tasks because:
- A model that always predicts "not fraud" would be 99.83% accurate but completely useless
- Standard training would be overwhelmed by the majority class
- Evaluation metrics like accuracy are misleading — precision, recall, and F1 matter more

---

## Dataset

- **Source:** Kaggle — ULB Machine Learning Group
- **Size:** 284,807 transactions, 31 columns
- **Features:** Time, Amount, V1–V28 (PCA-transformed anonymized features), Class
- **Class distribution:** 284,315 legitimate (99.83%) vs 492 fraud (0.17%)
- **No missing values** — confirmed during data cleaning

The V1–V28 features are already PCA-transformed for confidentiality. Only `Time` and `Amount` are in original scale.

---

## What I Did

### 1. Data Cleaning & Preprocessing

- Verified data types and confirmed zero missing values across all 31 columns
- Applied **RobustScaler** to `Time` and `Amount` columns (the V features are already scaled from PCA). RobustScaler was chosen over StandardScaler because it uses the median and IQR, making it less sensitive to the extreme outliers present in the `Amount` column (transactions range from \$0 to \$25,691)
- Created `Scaled_Time` and `Scaled_Amount` columns and dropped the originals
- Created separate DataFrames for fraud (`df_fraud`) and non-fraud (`df_cn`) transactions for easier comparison

### 2. Outlier Analysis

- Identified and visualized outliers per feature using the IQR method: `Q1 - 1.5*IQR` to `Q3 + 1.5*IQR`
- Plotted before/after outlier removal comparisons for key features (V1, V2, etc.)
- Kept outliers in the main dataset since in fraud detection, extreme values can be the actual fraud signal

### 3. Undersampling for Feature Analysis

To find which features are most useful for detecting fraud, I did a custom undersampling approach:
- Randomly sampled 1 non-fraud transaction 500 times to build a representative non-fraud sample
- Merged with all 492 fraud transactions for a balanced comparison dataset
- Computed a **combined feature importance score** = `0.5 × normalized_variance + 0.5 × |Pearson_correlation_with_class|`
- Top 10 features identified: **V17, V14, V12, V3, V10, V4, V16, V11, V7, V1**

### 4. EDA Visualizations (Matplotlib + Seaborn + Plotly)

- **Class distribution bar chart** — shows the extreme 578:1 imbalance visually
- **KDE plots** for top features (V17, V14, V12, V3, V10, V4, V16, V11) comparing fraud vs non-fraud distributions — clearly shows these features have very different distributions for the two classes
- **Box plots** of Scaled_Amount by class — fraud transactions tend to be smaller amounts
- **Time histograms** — non-fraud transactions follow a clear daily cycle; fraud transactions are more uniformly distributed across time
- **Scatter matrix** of top 4 features coloured by class — fraud points cluster separately from legitimate transactions
- **Feature scatter plots** for each pair of top features — shows how fraud forms distinct clusters

### 5. Interactive Dash Dashboard

Built a full interactive dashboard using Plotly Dash (runs at `http://127.0.0.1:8051`):

| Dashboard Section | What it shows |
|---|---|
| Class Distribution | Bar chart with toggle between count and percentage view |
| Correlation Analysis | Heatmap of feature correlations, separately for fraud and non-fraud subsets |
| Variance-Weighted Plot | Feature importance scores combining variance and correlation |
| Feature Distribution | Dropdown to select any feature — shows histogram, violin, or KDE plot split by class |
| Box Plots | Box plot of any feature by class, with option to remove outliers using IQR |
| Scatter Plot | Interactive scatter of any two features, coloured by class |
| Time Distribution | Histogram of transaction time, filter by class |
| Outlier Analysis | Per-feature bar or KDE chart showing outlier patterns |

All plots use dark theme (`plotly_dark`) and are fully interactive (zoom, hover, filter).

---

## Key Findings

- **V17, V14, V12** are the three most discriminative features — their distributions are almost completely separated between fraud and non-fraud (confirmed by both KDE plots and the combined variance-correlation score)
- **Fraud transactions are smaller in amount** — the median fraud amount is lower than legitimate, suggesting fraudsters test cards with small purchases
- **Fraud is time-independent** — legitimate transactions spike during daytime hours, but fraud transactions are roughly uniform across all 24 hours
- **Outliers often = fraud signals** — removing outliers by IQR would remove real fraud patterns

---

## Resume Points (What This Project Covers)

| Point | Evidence |
|---|---|
| Analyzed imbalanced dataset to identify fraud patterns | Class is 0.17% fraud — handled throughout with undersampling and custom scoring |
| Feature scaling, EDA visualization (Matplotlib, Seaborn) | RobustScaler on Time/Amount; KDE, histogram, box plots, scatter matrix |
| Created a dashboard to visualize results and insights | Full Plotly Dash app with 8 interactive sections, runs at port 8051 |
| Implemented undersampling to handle class imbalance | Custom 500-iteration undersampling + combined variance-correlation feature selection |

---

## How to Run

### Install dependencies
```bash
pip install -r requirements.txt
```

### Get the dataset
Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in the same folder as the notebook.

### Run the notebook
```bash
jupyter notebook CreditCard_Fraud_Detection.ipynb
```

Run all cells. The last cell starts the Dash dashboard at `http://127.0.0.1:8051`.

> **Note:** The dataset file (`creditcard.csv`, ~150MB) is not included in this repo. Download it from Kaggle using the link above.

---

## File Structure

```
.
├── CreditCard_Fraud_Detection.ipynb    full notebook — EDA, feature analysis, dashboard
├── requirements.txt                    Python dependencies
├── .gitignore
└── README.md
```

---

## Tech Stack

Python 3 · pandas · numpy · scikit-learn · matplotlib · seaborn · plotly · Dash · Jupyter
