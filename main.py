# ==========================================
# Customer Segmentation Analysis
# Oasis Infobyte Internship Project
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("dataset/ifood_df.csv")

# ==========================================
# FIRST 5 ROWS
# ==========================================

print("=" * 60)
print("FIRST 5 ROWS")
print("=" * 60)
print(df.head())

# ==========================================
# LAST 5 ROWS
# ==========================================

print("\n" + "=" * 60)
print("LAST 5 ROWS")
print("=" * 60)
print(df.tail())

# ==========================================
# DATASET SHAPE
# ==========================================

print("\n" + "=" * 60)
print("DATASET SHAPE")
print("=" * 60)
print(df.shape)

# ==========================================
# COLUMN NAMES
# ==========================================

print("\n" + "=" * 60)
print("COLUMN NAMES")
print("=" * 60)
print(df.columns)

# ==========================================
# DATASET INFORMATION
# ==========================================

print("\n" + "=" * 60)
print("DATASET INFORMATION")
print("=" * 60)
print(df.info())

# ==========================================
# MISSING VALUES
# ==========================================

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)
print(df.isnull().sum())

# ==========================================
# DUPLICATE ROWS
# ==========================================

print("\n" + "=" * 60)
print("DUPLICATE ROWS")
print("=" * 60)
print(df.duplicated().sum())

# ==========================================
# REMOVE DUPLICATES
# ==========================================

print("\n" + "=" * 60)
print("DATA SHAPE BEFORE REMOVING DUPLICATES")
print("=" * 60)
print(df.shape)

df = df.drop_duplicates()

print("\n" + "=" * 60)
print("DATA SHAPE AFTER REMOVING DUPLICATES")
print("=" * 60)
print(df.shape)

print("\n" + "=" * 60)
print("DUPLICATES AFTER CLEANING")
print("=" * 60)
print(df.duplicated().sum())

# ==========================================
# DESCRIPTIVE STATISTICS
# ==========================================

print("\n" + "=" * 60)
print("DESCRIPTIVE STATISTICS")
print("=" * 60)
print(df.describe())

# ==========================================
# AGE DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))
plt.hist(df["Age"], bins=15)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.savefig("images/age_distribution.png")
plt.close()

# ==========================================
# INCOME DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))
plt.hist(df["Income"], bins=20)
plt.title("Income Distribution")
plt.xlabel("Income")
plt.ylabel("Count")
plt.savefig("images/income_distribution.png")
plt.close()

# ==========================================
# SPENDING DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))
plt.hist(df["MntTotal"], bins=20)
plt.title("Customer Spending Distribution")
plt.xlabel("Total Spending")
plt.ylabel("Count")
plt.savefig("images/spending_distribution.png")
plt.close()

# ==========================================
# CORRELATION HEATMAP
# ==========================================

plt.figure(figsize=(14, 10))

corr = df.select_dtypes(include=["int64", "float64"]).corr()

sns.heatmap(corr)

plt.title("Correlation Heatmap")

plt.savefig("images/correlation_heatmap.png")

plt.close()

# ==========================================
# CUSTOMER SEGMENTATION USING K-MEANS
# ==========================================

X = df[["Income", "MntTotal"]]

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(X_scaled)

plt.figure(figsize=(10, 6))

plt.scatter(
    df["Income"],
    df["MntTotal"],
    c=df["Cluster"]
)

plt.title("Customer Segmentation using K-Means")

plt.xlabel("Income")

plt.ylabel("Total Spending")

plt.savefig("images/customer_segmentation.png")

plt.close()

# ==========================================
# CLUSTER SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("CUSTOMER CLUSTER SUMMARY")
print("=" * 60)

print(
    df.groupby("Cluster")[["Income", "MntTotal"]].mean()
)

print("\n✅ Analysis Completed Successfully!")
print("✅ Charts saved in the images folder.")