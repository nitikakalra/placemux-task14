import os
import json
import joblib
import warnings

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")

# Create required folders

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# Load Dataset

DATA_PATH = "data/Titanic-Dataset.csv"

print("=" * 60)
print("TASK 14 - DATA CLUSTER PARAMETER PREPARATION")
print("=" * 60)

try:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"\nDataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    if df.empty:
        raise ValueError("Dataset is empty.")

    print("\nDataset Loaded Successfully")
    print(f"Rows : {df.shape[0]}")
    print(f"Columns : {df.shape[1]}")

except Exception as e:
    print(f"\nError : {e}")
    exit()

# Remove duplicates

duplicates = df.duplicated().sum()

if duplicates > 0:
    print(f"\nRemoved {duplicates} duplicate rows.")
    df = df.drop_duplicates()
else:
    print("\nNo duplicate rows found.")

# Feature Selection

selected_features = [
    "Age",
    "Fare",
    "Pclass",
    "SibSp",
    "Parch"
]

print("\nSelected Features:")
print(selected_features)

for feature in selected_features:
    if feature not in df.columns:
        raise ValueError(f"Required feature '{feature}' is missing.")


cluster_df = df[selected_features].copy()

# Missing Values

missing = cluster_df.isnull().sum()

print("\nMissing Values Before Imputation:")
print(missing)

cluster_df["Age"] = cluster_df["Age"].fillna(cluster_df["Age"].median())
cluster_df["Fare"] = cluster_df["Fare"].fillna(cluster_df["Fare"].median())

print("\nMissing Values After Imputation:")
print(cluster_df.isnull().sum())

# Ensure numeric data

try:
    cluster_df = cluster_df.apply(pd.to_numeric)
except Exception:
    raise ValueError("Selected features must be numeric.")

if cluster_df.isnull().sum().sum() > 0:
    raise ValueError("Dataset still contains missing values after preprocessing.")

# Standard Scaling

print("\nScaling Features...")

try:
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(cluster_df)

    joblib.dump(scaler, "models/scaler.pkl")

    print("Scaler saved successfully.")

except Exception as e:
    raise RuntimeError(f"Scaling failed: {e}")

# PCA

print("\nApplying PCA...")

try:
    pca = PCA(n_components=2, random_state=42)

    pca_data = pca.fit_transform(scaled_data)

    joblib.dump(pca, "models/pca.pkl")

    print("PCA completed.")
    print("Explained Variance Ratio:")
    print(pca.explained_variance_ratio_)

except Exception as e:
    raise RuntimeError(f"PCA failed: {e}")

# Save PCA Visualization

plt.figure(figsize=(7,5))
plt.scatter(
    pca_data[:,0],
    pca_data[:,1],
    alpha=0.6
)
plt.title("PCA Projection")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.grid(True)
plt.savefig("outputs/pca_visualization.png")
plt.close()

# Elbow Method

print("\nRunning Elbow Method...")

wcss = []

max_k = min(10, len(cluster_df)-1)

for k in range(2, max_k+1):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(scaled_data)

    wcss.append(model.inertia_)


plt.figure(figsize=(7,5))
plt.plot(range(2,max_k+1), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.grid(True)
plt.savefig("outputs/elbow_plot.png")
plt.close()

# Silhouette Analysis

print("\nCalculating Silhouette Scores...")

scores = []

best_score = -1
best_k = 2

for k in range(2,max_k+1):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(scaled_data)

    score = silhouette_score(scaled_data, labels)

    scores.append(score)

    print(f"k = {k}   Score = {score:.4f}")

    if score > best_score:
        best_score = score
        best_k = k


plt.figure(figsize=(7,5))
plt.plot(range(2,max_k+1), scores, marker='o')
plt.title("Silhouette Scores")
plt.xlabel("k")
plt.ylabel("Score")
plt.grid(True)
plt.savefig("outputs/silhouette_scores.png")
plt.close()

# Save Prepared Dataset

prepared_df = pd.DataFrame(
    scaled_data,
    columns=selected_features
)

prepared_df.to_csv(
    "data/prepared_dataset.csv",
    index=False
)

print("\nPrepared dataset saved.")

# Save Parameters

params = {

    "selected_features": selected_features,

    "scaling_method": "StandardScaler",

    "pca_components": 2,

    "best_k": int(best_k),

    "best_silhouette_score": float(best_score)

}

with open(
    "models/clustering_params.json",
    "w"
) as file:

    json.dump(params, file, indent=4)

# Save Silhouette Scores

silhouette_df = pd.DataFrame({
    "k": range(2, max_k + 1),
    "silhouette_score": scores
})

silhouette_df.to_csv(
    "outputs/silhouette_scores.csv",
    index=False
)

print("Silhouette scores saved successfully.")

# Summary

print("\n" + "="*60)
print("PIPELINE COMPLETED SUCCESSFULLY")
print("="*60)

print(f"\nBest k : {best_k}")
print(f"Best Silhouette Score : {best_score:.4f}")

print("\nGenerated Files")

print("-------------------------")

print("models/scaler.pkl")
print("models/pca.pkl")
print("models/clustering_params.json")

print("outputs/elbow_plot.png")
print("outputs/silhouette_scores.png")
print("outputs/pca_visualization.png")

print("data/prepared_dataset.csv")