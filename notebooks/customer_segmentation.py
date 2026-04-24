"""
Customer Segmentation with AI - Advanced Clustering & Analysis
==============================================================

This project demonstrates advanced machine learning techniques for customer segmentation,
including K-Means clustering, hierarchical clustering, and RFM analysis with AI-driven insights.

Author: Najm Alsanami
Date: April 2026
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
from scipy.cluster.hierarchy import dendrogram, linkage
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("=" * 80)
print("CUSTOMER SEGMENTATION WITH AI - ADVANCED CLUSTERING ANALYSIS")
print("=" * 80)

# ============================================================================
# 1. DATA GENERATION (Realistic Customer Data)
# ============================================================================

print("\n[1] Generating Realistic Customer Dataset...")

np.random.seed(42)

# Generate customer data
n_customers = 500

# Customer demographics and behavior
customers = pd.DataFrame({
    'Customer_ID': range(1, n_customers + 1),
    'Age': np.random.normal(45, 15, n_customers).astype(int),
    'Income': np.random.normal(75000, 30000, n_customers).astype(int),
    'Tenure_Months': np.random.randint(1, 120, n_customers),
})

# Ensure realistic values
customers['Age'] = customers['Age'].clip(18, 80)
customers['Income'] = customers['Income'].clip(20000, 200000)

# Customer purchase behavior
customers['Total_Purchases'] = np.random.exponential(50, n_customers).astype(int) + 1
customers['Average_Order_Value'] = np.random.normal(150, 50, n_customers).clip(20, 500)
customers['Purchase_Frequency'] = np.random.exponential(10, n_customers) + 1
customers['Last_Purchase_Days_Ago'] = np.random.exponential(30, n_customers).astype(int)

# Customer engagement
customers['Website_Visits'] = np.random.exponential(20, n_customers).astype(int)
customers['Email_Opens'] = np.random.exponential(15, n_customers).astype(int)
customers['Support_Tickets'] = np.random.poisson(2, n_customers)

# Calculate RFM metrics
customers['Recency'] = customers['Last_Purchase_Days_Ago']
customers['Frequency'] = customers['Total_Purchases']
customers['Monetary'] = customers['Total_Purchases'] * customers['Average_Order_Value']

print(f"✓ Generated {len(customers):,} customer records")
print(f"✓ Features: {len(customers.columns)} dimensions")

# Save data
customers.to_csv('/home/ubuntu/customer-segmentation-ai/data/customers_data.csv', index=False)
print("✓ Data saved to: data/customers_data.csv")

# ============================================================================
# 2. EXPLORATORY DATA ANALYSIS
# ============================================================================

print("\n[2] Performing Exploratory Data Analysis...")

print("\n--- CUSTOMER STATISTICS ---")
print(f"Total Customers: {len(customers):,}")
print(f"\nAge Statistics:")
print(f"  Mean: {customers['Age'].mean():.1f} years")
print(f"  Median: {customers['Age'].median():.1f} years")
print(f"  Range: {customers['Age'].min()}-{customers['Age'].max()} years")

print(f"\nIncome Statistics:")
print(f"  Mean: ${customers['Income'].mean():,.0f}")
print(f"  Median: ${customers['Income'].median():,.0f}")
print(f"  Range: ${customers['Income'].min():,.0f}-${customers['Income'].max():,.0f}")

print(f"\nPurchase Statistics:")
print(f"  Total Purchases: {customers['Total_Purchases'].sum():,}")
print(f"  Average Purchases per Customer: {customers['Total_Purchases'].mean():.1f}")
print(f"  Total Revenue: ${customers['Monetary'].sum():,.0f}")
print(f"  Average Customer Value: ${customers['Monetary'].mean():,.0f}")

print(f"\nEngagement Statistics:")
print(f"  Avg Website Visits: {customers['Website_Visits'].mean():.1f}")
print(f"  Avg Email Opens: {customers['Email_Opens'].mean():.1f}")
print(f"  Avg Support Tickets: {customers['Support_Tickets'].mean():.1f}")

# ============================================================================
# 3. FEATURE ENGINEERING & NORMALIZATION
# ============================================================================

print("\n[3] Feature Engineering & Normalization...")

# Select features for clustering
clustering_features = [
    'Age', 'Income', 'Tenure_Months', 'Total_Purchases',
    'Average_Order_Value', 'Purchase_Frequency', 'Last_Purchase_Days_Ago',
    'Website_Visits', 'Email_Opens', 'Support_Tickets'
]

X = customers[clustering_features].copy()

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X_scaled, columns=clustering_features)

print(f"✓ Features selected: {len(clustering_features)}")
print(f"✓ Data normalized using StandardScaler")

# ============================================================================
# 4. OPTIMAL CLUSTERS DETERMINATION
# ============================================================================

print("\n[4] Determining Optimal Number of Clusters...")

# Elbow method and Silhouette score
inertias = []
silhouette_scores = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))

# Find optimal k
optimal_k = K_range[np.argmax(silhouette_scores)]
print(f"\n--- CLUSTERING OPTIMIZATION ---")
print(f"Silhouette Scores:")
for k, score in zip(K_range, silhouette_scores):
    marker = " ← OPTIMAL" if k == optimal_k else ""
    print(f"  K={k}: {score:.4f}{marker}")

print(f"\n✓ Optimal number of clusters: {optimal_k}")

# ============================================================================
# 5. K-MEANS CLUSTERING
# ============================================================================

print(f"\n[5] Performing K-Means Clustering (K={optimal_k})...")

kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
customers['KMeans_Cluster'] = kmeans.fit_predict(X_scaled)

# Cluster statistics
print(f"\n--- K-MEANS RESULTS ---")
for cluster in sorted(customers['KMeans_Cluster'].unique()):
    cluster_data = customers[customers['KMeans_Cluster'] == cluster]
    print(f"\nCluster {cluster}: {len(cluster_data)} customers ({len(cluster_data)/len(customers)*100:.1f}%)")
    print(f"  Avg Age: {cluster_data['Age'].mean():.1f} years")
    print(f"  Avg Income: ${cluster_data['Income'].mean():,.0f}")
    print(f"  Avg Purchases: {cluster_data['Total_Purchases'].mean():.1f}")
    print(f"  Avg Customer Value: ${cluster_data['Monetary'].mean():,.0f}")

# ============================================================================
# 6. HIERARCHICAL CLUSTERING
# ============================================================================

print(f"\n[6] Performing Hierarchical Clustering...")

# Use a sample for dendrogram (full dataset too large)
sample_indices = np.random.choice(len(X_scaled), size=100, replace=False)
X_sample = X_scaled[sample_indices]

linkage_matrix = linkage(X_sample, method='ward')
hierarchical = AgglomerativeClustering(n_clusters=optimal_k, linkage='ward')
customers['Hierarchical_Cluster'] = hierarchical.fit_predict(X_scaled)

print(f"✓ Hierarchical clustering completed")
print(f"✓ Number of clusters: {optimal_k}")

# ============================================================================
# 7. RFM ANALYSIS & SEGMENTATION
# ============================================================================

print(f"\n[7] Performing RFM Analysis...")

# Calculate RFM scores (1-5 scale)
customers['R_Score'] = pd.qcut(customers['Recency'], 5, labels=[5, 4, 3, 2, 1], duplicates='drop')
customers['F_Score'] = pd.qcut(customers['Frequency'].rank(method='first'), 5, labels=[1, 2, 3, 4, 5], duplicates='drop')
customers['M_Score'] = pd.qcut(customers['Monetary'], 5, labels=[1, 2, 3, 4, 5], duplicates='drop')

# Convert to numeric
customers['R_Score'] = customers['R_Score'].astype(int)
customers['F_Score'] = customers['F_Score'].astype(int)
customers['M_Score'] = customers['M_Score'].astype(int)

# RFM Segment
customers['RFM_Score'] = customers['R_Score'] + customers['F_Score'] + customers['M_Score']

# Segment labels
def rfm_segment(score):
    if score >= 13:
        return 'Champions'
    elif score >= 10:
        return 'Loyal Customers'
    elif score >= 7:
        return 'Potential Loyalists'
    elif score >= 5:
        return 'At Risk'
    else:
        return 'Lost'

customers['RFM_Segment'] = customers['RFM_Score'].apply(rfm_segment)

print(f"\n--- RFM SEGMENTATION ---")
rfm_counts = customers['RFM_Segment'].value_counts()
for segment, count in rfm_counts.items():
    print(f"{segment}: {count} customers ({count/len(customers)*100:.1f}%)")

# ============================================================================
# 8. CLUSTER PROFILING & INSIGHTS
# ============================================================================

print(f"\n[8] Generating Cluster Profiles & AI Insights...")

cluster_profiles = []

for cluster in sorted(customers['KMeans_Cluster'].unique()):
    cluster_data = customers[customers['KMeans_Cluster'] == cluster]
    
    profile = {
        'Cluster': cluster,
        'Size': len(cluster_data),
        'Avg_Age': cluster_data['Age'].mean(),
        'Avg_Income': cluster_data['Income'].mean(),
        'Avg_Purchases': cluster_data['Total_Purchases'].mean(),
        'Avg_Customer_Value': cluster_data['Monetary'].mean(),
        'Avg_Tenure': cluster_data['Tenure_Months'].mean(),
        'Avg_Engagement': cluster_data['Website_Visits'].mean(),
        'Dominant_RFM': cluster_data['RFM_Segment'].mode()[0] if len(cluster_data) > 0 else 'N/A'
    }
    cluster_profiles.append(profile)

cluster_profiles_df = pd.DataFrame(cluster_profiles)
print("\n--- CLUSTER PROFILES ---")
print(cluster_profiles_df.to_string(index=False))

# Save profiles
cluster_profiles_df.to_csv('/home/ubuntu/customer-segmentation-ai/results/cluster_profiles.csv', index=False)

# ============================================================================
# 9. CLUSTERING QUALITY METRICS
# ============================================================================

print(f"\n[9] Evaluating Clustering Quality...")

silhouette_avg = silhouette_score(X_scaled, customers['KMeans_Cluster'])
davies_bouldin = davies_bouldin_score(X_scaled, customers['KMeans_Cluster'])

print(f"\n--- CLUSTERING METRICS ---")
print(f"Silhouette Score: {silhouette_avg:.4f}")
print(f"  (Range: -1 to 1, higher is better)")
print(f"  Interpretation: {'Excellent' if silhouette_avg > 0.5 else 'Good' if silhouette_avg > 0.3 else 'Fair'}")
print(f"\nDavies-Bouldin Index: {davies_bouldin:.4f}")
print(f"  (Lower is better)")
print(f"  Interpretation: {'Excellent' if davies_bouldin < 1 else 'Good' if davies_bouldin < 1.5 else 'Fair'}")

# ============================================================================
# 10. VISUALIZATIONS
# ============================================================================

print(f"\n[10] Creating Visualizations...")

fig = plt.figure(figsize=(18, 12))

# 1. Elbow Curve
ax1 = plt.subplot(3, 3, 1)
ax1.plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
ax1.axvline(x=optimal_k, color='r', linestyle='--', label=f'Optimal K={optimal_k}')
ax1.set_title('Elbow Method', fontsize=12, fontweight='bold')
ax1.set_xlabel('Number of Clusters (K)')
ax1.set_ylabel('Inertia')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 2. Silhouette Scores
ax2 = plt.subplot(3, 3, 2)
ax2.plot(K_range, silhouette_scores, 'go-', linewidth=2, markersize=8)
ax2.axvline(x=optimal_k, color='r', linestyle='--', label=f'Optimal K={optimal_k}')
ax2.set_title('Silhouette Score', fontsize=12, fontweight='bold')
ax2.set_xlabel('Number of Clusters (K)')
ax2.set_ylabel('Silhouette Score')
ax2.legend()
ax2.grid(True, alpha=0.3)

# 3. Cluster Size Distribution
ax3 = plt.subplot(3, 3, 3)
cluster_sizes = customers['KMeans_Cluster'].value_counts().sort_index()
ax3.bar(cluster_sizes.index, cluster_sizes.values, color='#2E86AB')
ax3.set_title('Cluster Size Distribution', fontsize=12, fontweight='bold')
ax3.set_xlabel('Cluster')
ax3.set_ylabel('Number of Customers')
for i, v in enumerate(cluster_sizes.values):
    ax3.text(i, v + 5, str(v), ha='center', fontweight='bold')

# 4. Age Distribution by Cluster
ax4 = plt.subplot(3, 3, 4)
for cluster in sorted(customers['KMeans_Cluster'].unique()):
    cluster_data = customers[customers['KMeans_Cluster'] == cluster]
    ax4.hist(cluster_data['Age'], alpha=0.5, label=f'Cluster {cluster}', bins=15)
ax4.set_title('Age Distribution by Cluster', fontsize=12, fontweight='bold')
ax4.set_xlabel('Age')
ax4.set_ylabel('Frequency')
ax4.legend()
ax4.grid(True, alpha=0.3)

# 5. Income Distribution by Cluster
ax5 = plt.subplot(3, 3, 5)
customers.boxplot(column='Income', by='KMeans_Cluster', ax=ax5)
ax5.set_title('Income Distribution by Cluster', fontsize=12, fontweight='bold')
ax5.set_xlabel('Cluster')
ax5.set_ylabel('Income ($)')
plt.sca(ax5)
plt.xticks(range(1, optimal_k + 1), range(0, optimal_k))

# 6. Customer Value by Cluster
ax6 = plt.subplot(3, 3, 6)
cluster_values = customers.groupby('KMeans_Cluster')['Monetary'].mean()
ax6.bar(cluster_values.index, cluster_values.values, color='#A23B72')
ax6.set_title('Average Customer Value by Cluster', fontsize=12, fontweight='bold')
ax6.set_xlabel('Cluster')
ax6.set_ylabel('Customer Value ($)')
for i, v in enumerate(cluster_values.values):
    ax6.text(i, v + 500, f'${v:,.0f}', ha='center', fontweight='bold', fontsize=9)

# 7. RFM Segment Distribution
ax7 = plt.subplot(3, 3, 7)
rfm_dist = customers['RFM_Segment'].value_counts()
colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E']
ax7.pie(rfm_dist.values, labels=rfm_dist.index, autopct='%1.1f%%', colors=colors[:len(rfm_dist)])
ax7.set_title('RFM Segment Distribution', fontsize=12, fontweight='bold')

# 8. Tenure vs Purchase Frequency
ax8 = plt.subplot(3, 3, 8)
scatter = ax8.scatter(customers['Tenure_Months'], customers['Total_Purchases'], 
                     c=customers['KMeans_Cluster'], cmap='tab10', s=50, alpha=0.6)
ax8.set_title('Tenure vs Purchase Frequency', fontsize=12, fontweight='bold')
ax8.set_xlabel('Tenure (Months)')
ax8.set_ylabel('Total Purchases')
plt.colorbar(scatter, ax=ax8, label='Cluster')
ax8.grid(True, alpha=0.3)

# 9. Engagement Metrics by Cluster
ax9 = plt.subplot(3, 3, 9)
engagement_data = customers.groupby('KMeans_Cluster')[['Website_Visits', 'Email_Opens']].mean()
x = np.arange(len(engagement_data))
width = 0.35
ax9.bar(x - width/2, engagement_data['Website_Visits'], width, label='Website Visits', color='#2E86AB')
ax9.bar(x + width/2, engagement_data['Email_Opens'], width, label='Email Opens', color='#A23B72')
ax9.set_title('Engagement Metrics by Cluster', fontsize=12, fontweight='bold')
ax9.set_xlabel('Cluster')
ax9.set_ylabel('Average Count')
ax9.set_xticks(x)
ax9.set_xticklabels(range(optimal_k))
ax9.legend()
ax9.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('/home/ubuntu/customer-segmentation-ai/visualizations/segmentation_dashboard.png', dpi=300, bbox_inches='tight')
print("✓ Dashboard saved to: visualizations/segmentation_dashboard.png")

# ============================================================================
# 11. SUMMARY REPORT
# ============================================================================

print("\n" + "=" * 80)
print("CUSTOMER SEGMENTATION ANALYSIS SUMMARY")
print("=" * 80)

summary_report = f"""
PROJECT: Customer Segmentation with AI
DATE: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

DATASET OVERVIEW:
=================
Total Customers: {len(customers):,}
Features Used: {len(clustering_features)}
Age Range: {customers['Age'].min()}-{customers['Age'].max()} years
Income Range: ${customers['Income'].min():,}-${customers['Income'].max():,}
Total Revenue: ${customers['Monetary'].sum():,.0f}

CLUSTERING RESULTS:
===================
Optimal Number of Clusters: {optimal_k}
Silhouette Score: {silhouette_avg:.4f}
Davies-Bouldin Index: {davies_bouldin:.4f}
Quality Assessment: {'Excellent' if silhouette_avg > 0.5 else 'Good' if silhouette_avg > 0.3 else 'Fair'}

CLUSTER BREAKDOWN:
==================
"""

for _, row in cluster_profiles_df.iterrows():
    summary_report += f"""
Cluster {int(row['Cluster'])}: {int(row['Size'])} customers
  - Average Age: {row['Avg_Age']:.1f} years
  - Average Income: ${row['Avg_Income']:,.0f}
  - Average Purchases: {row['Avg_Purchases']:.1f}
  - Average Customer Value: ${row['Avg_Customer_Value']:,.0f}
  - Average Tenure: {row['Avg_Tenure']:.1f} months
  - Average Engagement: {row['Avg_Engagement']:.1f} visits
  - Dominant RFM Segment: {row['Dominant_RFM']}
"""

summary_report += f"""

RFM SEGMENTATION:
=================
"""

for segment, count in rfm_counts.items():
    summary_report += f"{segment}: {count} customers ({count/len(customers)*100:.1f}%)\n"

summary_report += f"""

KEY INSIGHTS & RECOMMENDATIONS:
================================
1. {cluster_profiles_df.loc[cluster_profiles_df['Avg_Customer_Value'].idxmax(), 'Dominant_RFM']} segment has highest value
2. Cluster {int(cluster_profiles_df['Avg_Customer_Value'].idxmax())} is most valuable (${cluster_profiles_df['Avg_Customer_Value'].max():,.0f} avg)
3. Cluster {int(cluster_profiles_df['Size'].idxmax())} is largest ({int(cluster_profiles_df['Size'].max())} customers)
4. Focus retention efforts on 'At Risk' and 'Lost' segments
5. Develop targeted marketing for each cluster based on profiles

FILES GENERATED:
================
✓ data/customers_data.csv - Raw customer data
✓ results/cluster_profiles.csv - Cluster profiles
✓ visualizations/segmentation_dashboard.png - Dashboard

TECHNICAL DETAILS:
==================
Algorithms Used:
  - K-Means Clustering
  - Hierarchical Clustering
  - RFM Analysis

Evaluation Metrics:
  - Silhouette Score
  - Davies-Bouldin Index
  - Elbow Method

Features Analyzed: {', '.join(clustering_features)}
"""

print(summary_report)

# Save report
with open('/home/ubuntu/customer-segmentation-ai/results/segmentation_report.txt', 'w') as f:
    f.write(summary_report)
print("✓ Report saved to: results/segmentation_report.txt")

# Save segmented customers
customers.to_csv('/home/ubuntu/customer-segmentation-ai/results/customers_segmented.csv', index=False)
print("✓ Segmented customers saved to: results/customers_segmented.csv")

print("\n" + "=" * 80)
print("SEGMENTATION ANALYSIS COMPLETE!")
print("=" * 80)
