# ============================================
# ECOMMERCE CUSTOMER SEGMENTATION + RECOMMENDER
# ============================================

import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings

warnings.filterwarnings("ignore")

# ------------------------------
# 1. LOAD DATA
# ------------------------------
df = pd.read_csv("ecommerce customer segmentation_unsupervised.csv", encoding='latin1')
print("✅ Data Loaded Successfully")

# ------------------------------
# 2. DATA CLEANING
# ------------------------------
df.dropna(subset=['CustomerID', 'Product', 'Quantity', 'Price'], inplace=True)
df.drop_duplicates(inplace=True)

if 'TransactionDate' in df.columns:
    df['TransactionDate'] = pd.to_datetime(df['TransactionDate'], errors='coerce')
    df.dropna(subset=['TransactionDate'], inplace=True)

df = df[(df['Quantity'] > 0) & (df['Price'] > 0)]

# ------------------------------
# 3. FEATURE ENGINEERING
# ------------------------------
df['TotalAmount'] = df['Quantity'] * df['Price']

# ------------------------------
# 4. CLUSTERING
# ------------------------------
features = df[['Quantity', 'Price', 'TotalAmount']]
scaler = StandardScaler()
scaled_data = scaler.fit_transform(features)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(scaled_data)
df['Cluster'] = clusters

score = silhouette_score(scaled_data, clusters)
print(f"Silhouette Score: {score:.3f}")

# ------------------------------
# 5. DYNAMIC CLUSTER LABELS
# ------------------------------
# Assign Low/Medium/High dynamically based on average TotalAmount
cluster_means = df.groupby('Cluster')['TotalAmount'].mean().sort_values()
cluster_labels = {}
for i, cluster_id in enumerate(cluster_means.index):
    if i == 0:
        cluster_labels[cluster_id] = "Low Spender"
    elif i == 1:
        cluster_labels[cluster_id] = "Medium Spender"
    else:
        cluster_labels[cluster_id] = "High Spender"

df['Cluster_Label'] = df['Cluster'].map(cluster_labels)

# Save cluster summary for Streamlit
cluster_summary = df.groupby('Cluster')[['Quantity','Price','TotalAmount']].mean().reset_index()
cluster_summary.to_csv("cluster_summary.csv", index=False)

# ------------------------------
# 6. POPULAR PRODUCTS RECOMMENDATION
# ------------------------------
top_products = df['Product'].value_counts().reset_index()
top_products.columns = ['Product', 'Count']
top_products.to_csv("association_rules.csv", index=False)

# ------------------------------
# 7. SAVE MODEL
# ------------------------------
pickle.dump(kmeans, open("ecom_kmeans_model.pkl", "wb"))
pickle.dump(scaler, open("ecom_scaler.pkl", "wb"))

print("✅ Model and scaler saved successfully")
print("✅ association_rules.csv created successfully")
print("✅ cluster_summary.csv created successfully")
print("🚀 PROJECT COMPLETED SUCCESSFULLY")