# PlaceMux Task 14 – Data Cluster Parameter Preparation

## Overview

This project demonstrates the data preparation phase required before performing clustering on a dataset. The Titanic dataset is used to perform feature selection, missing value handling, feature scaling, dimensionality reduction using Principal Component Analysis (PCA), and cluster parameter selection using the Elbow Method and Silhouette Score.

The objective is to prepare a clean, standardized, and reproducible dataset suitable for clustering while selecting an appropriate number of clusters based on quantitative evaluation.

---

## Objectives

- Select meaningful numerical features for clustering.
- Handle missing values and validate the dataset.
- Standardize numerical features using StandardScaler.
- Apply Principal Component Analysis (PCA).
- Determine the optimal number of clusters using the Elbow Method and Silhouette Score.
- Save the prepared dataset and preprocessing artifacts for future clustering tasks.

---

## Dataset

Dataset Used: Titanic Dataset

Total Records: 891

Selected Features:

- Age
- Fare
- Pclass
- SibSp
- Parch

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib
- JSON

---

## Project Workflow

1. Load the Titanic dataset.
2. Validate dataset integrity.
3. Remove duplicate records.
4. Handle missing values using median imputation.
5. Select numerical features for clustering.
6. Scale features using StandardScaler.
7. Apply PCA with two principal components.
8. Perform the Elbow Method analysis.
9. Calculate Silhouette Scores.
10. Select the optimal value of k.
11. Save the prepared dataset, preprocessing models, parameters, and visualization outputs.

---

## Generated Outputs

### Data

- prepared_dataset.csv

### Models

- scaler.pkl
- pca.pkl
- clustering_params.json

### Visualizations

- elbow_plot.png
- silhouette_scores.png
- pca_visualization.png

---

## Best Clustering Parameters

Optimal Number of Clusters (k): 5

Best Silhouette Score: 0.4289

---

## Error Handling

The program validates:

- Missing dataset
- Empty dataset
- Missing required columns
- Missing values
- Duplicate records
- Non-numeric feature values
- Scaling failures
- PCA failures
- Invalid clustering parameters

---

## Project Structure

```
Placemux Task 14/
│
├── data/
│   ├── Titanic-Dataset.csv
│   └── prepared_dataset.csv
│
├── models/
│   ├── scaler.pkl
│   ├── pca.pkl
│   └── clustering_params.json
│
├── outputs/
│   ├── elbow_plot.png
│   ├── silhouette_scores.png
│   └── pca_visualization.png
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Future Scope

The prepared dataset and preprocessing pipeline can be directly used with clustering algorithms such as K-Means, Hierarchical Clustering, or DBSCAN for passenger segmentation and future machine learning tasks.

---

## Author

Nitika 