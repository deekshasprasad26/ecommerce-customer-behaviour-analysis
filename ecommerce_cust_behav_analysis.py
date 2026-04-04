# ==============================
# STREAMLIT APP - ECOMMERCE CUSTOMER SEGMENTATION
# ==============================

import streamlit as st
import pickle
import numpy as np
import pandas as pd

# ------------------------------
# 1. LOAD MODEL & DATA
# ------------------------------
model = pickle.load(open("ecom_kmeans_model.pkl", "rb"))
scaler = pickle.load(open("ecom_scaler.pkl", "rb"))

cluster_summary = pd.read_csv("cluster_summary.csv")

# Load dynamic cluster labels
# (Use the same logic as in model script)
cluster_means = cluster_summary.sort_values('TotalAmount')['Cluster'].values
dynamic_labels = {}
for i, cluster_id in enumerate(cluster_means):
    if i == 0:
        dynamic_labels[cluster_id] = "Low Spender"
    elif i == 1:
        dynamic_labels[cluster_id] = "Medium Spender"
    else:
        dynamic_labels[cluster_id] = "High Spender"

st.set_page_config(page_title="🛒 Ecommerce Customer Analysis", layout="wide")
st.title("🛒 Ecommerce Customer Segmentation & Recommendation")

# ------------------------------
# 2. USER INPUT
# ------------------------------
st.header("Enter Customer Details")

quantity = st.number_input("Quantity", min_value=1.0, value=1.0)
price = st.number_input("Price", min_value=1.0, value=1.0)
total_amount = quantity * price

# ------------------------------
# 3. PREDICT CUSTOMER CLUSTER
# ------------------------------
if st.button("Predict Segment"):
    features = np.array([[quantity, price, total_amount]])
    scaled_features = scaler.transform(features)
    
    cluster_idx = model.predict(scaled_features)[0]
    label = dynamic_labels[cluster_idx]
    
    st.success(f"Customer belongs to Cluster: {cluster_idx} ({label})")
    
    # Show comparison with cluster averages
    cluster_avg = cluster_summary[cluster_summary['Cluster'] == cluster_idx][['Quantity','Price','TotalAmount']]
    customer_data = pd.DataFrame({
        'Quantity':[quantity],
        'Price':[price],
        'TotalAmount':[total_amount]
    })
    st.subheader("Customer vs Cluster Average")
    st.table(pd.concat([customer_data, cluster_avg], ignore_index=True))

# ------------------------------
# 4. TOP PRODUCTS RECOMMENDATION
# ------------------------------
st.header("📌 Recommended Products")

try:
    rec = pd.read_csv("association_rules.csv")
    
    st.subheader("🔥 Top Trending Products")
    st.table(rec.head(5))
    
    st.subheader("📊 Product Popularity")
    st.bar_chart(rec.set_index('Product').head(10))

except FileNotFoundError:
    st.warning("⚠️ Run ecommerce_model.py first to generate recommendations")