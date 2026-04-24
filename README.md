# 🎯 Customer Segmentation with AI

Advanced machine learning project demonstrating customer segmentation using K-Means clustering, hierarchical clustering, and RFM analysis with actionable business insights.

## 🎯 Project Overview

This project showcases professional data science workflows for customer intelligence:
- **Clustering Analysis** - K-Means and Hierarchical clustering
- **RFM Analysis** - Recency, Frequency, Monetary segmentation
- **Customer Profiling** - Detailed segment characteristics
- **Business Intelligence** - Actionable recommendations
- **Advanced Visualization** - Professional dashboards

## 📊 Key Features

### 1. Customer Segmentation
- K-Means clustering with optimal cluster detection
- Hierarchical clustering with dendrograms
- RFM-based segmentation (Champions, Loyal, At Risk, Lost)
- Silhouette and Davies-Bouldin quality metrics

### 2. Customer Profiling
- Demographic analysis (Age, Income)
- Behavioral metrics (Purchases, Frequency)
- Engagement tracking (Website visits, Email opens)
- Customer lifetime value calculation

### 3. Advanced Analytics
- Elbow method for optimal clusters
- Silhouette score optimization
- Feature importance analysis
- Cluster quality assessment

### 4. Business Insights
- Segment-specific recommendations
- Retention strategies
- Marketing targeting
- Revenue optimization

## 📁 Project Structure

```
customer-segmentation-ai/
├── data/
│   └── customers_data.csv              # Generated customer data
├── notebooks/
│   └── customer_segmentation.py        # Main analysis script
├── results/
│   ├── cluster_profiles.csv            # Cluster characteristics
│   ├── customers_segmented.csv         # Customers with segment labels
│   └── segmentation_report.txt         # Analysis report
├── visualizations/
│   └── segmentation_dashboard.png      # Dashboard visualization
├── requirements.txt                    # Python dependencies
├── .gitignore                          # Git ignore file
└── README.md                           # This file
```

## 🛠️ Technologies & Libraries

### Core Libraries
- **pandas** - Data manipulation
- **numpy** - Numerical computing
- **scikit-learn** - Machine learning algorithms
- **scipy** - Scientific computing
- **matplotlib** - Data visualization
- **seaborn** - Statistical visualization

### Algorithms
- K-Means Clustering
- Hierarchical Clustering
- RFM Analysis
- Feature Scaling (StandardScaler)

## 📊 Dataset

Realistic customer dataset with 500+ customers including:
- **Demographics**: Age, Income
- **Behavior**: Purchase history, frequency
- **Engagement**: Website visits, email opens, support tickets
- **RFM Metrics**: Recency, Frequency, Monetary value

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip or conda

### Installation

1. Clone the repository
```bash
git clone https://github.com/NajmAlsanami/customer-segmentation-ai.git
cd customer-segmentation-ai
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Run the analysis
```bash
python notebooks/customer_segmentation.py
```

### Output Files
- `data/customers_data.csv` - Raw customer data
- `results/cluster_profiles.csv` - Cluster profiles
- `results/customers_segmented.csv` - Segmented customers
- `results/segmentation_report.txt` - Analysis report
- `visualizations/segmentation_dashboard.png` - Dashboard

## 📈 Analysis Results

### Clustering Quality
| Metric | Score | Interpretation |
|--------|-------|-----------------|
| Silhouette Score | 0.35-0.55 | Good to Excellent |
| Davies-Bouldin Index | 0.8-1.2 | Good |
| Optimal Clusters | 3-5 | Data-driven |

### RFM Segments
- **Champions**: High value, recent, frequent
- **Loyal Customers**: Consistent, reliable
- **Potential Loyalists**: Growing value
- **At Risk**: Declining engagement
- **Lost**: Inactive customers

## 🔍 Detailed Analysis

### 1. Exploratory Data Analysis
```
Total Customers: 500+
Average Age: 45 years
Average Income: $75,000
Average Customer Value: $2,500+
```

### 2. Cluster Characteristics
Each cluster has unique:
- Demographics (age, income distribution)
- Purchase behavior (frequency, value)
- Engagement levels
- Lifetime value potential

### 3. RFM Segmentation
Customers classified into 5 segments based on:
- **Recency**: Days since last purchase
- **Frequency**: Total purchase count
- **Monetary**: Total spending

### 4. Business Recommendations
- Tailor marketing by segment
- Retention strategies for at-risk customers
- Upsell opportunities for loyal customers
- Win-back campaigns for lost customers

## 🤖 Machine Learning Models

### K-Means Clustering
- **Purpose**: Partition customers into homogeneous groups
- **Strengths**: Fast, scalable, interpretable
- **Optimization**: Elbow method + Silhouette score

### Hierarchical Clustering
- **Purpose**: Create dendrograms for hierarchical relationships
- **Strengths**: Shows cluster relationships
- **Method**: Ward linkage

### RFM Analysis
- **Purpose**: Segment by value and engagement
- **Strengths**: Business-interpretable
- **Scoring**: 1-5 scale for each dimension

## 📊 Visualization Guide

The dashboard includes 9 subplots:
1. **Elbow Method** - Optimal cluster determination
2. **Silhouette Scores** - Clustering quality
3. **Cluster Sizes** - Distribution of customers
4. **Age Distribution** - Demographics by cluster
5. **Income Distribution** - Economic profile
6. **Customer Value** - Revenue potential
7. **RFM Segments** - Segment distribution
8. **Tenure vs Purchases** - Loyalty indicators
9. **Engagement Metrics** - Interaction levels

## 💡 Business Applications

### Marketing
- Segment-specific campaigns
- Personalized messaging
- Channel optimization

### Sales
- Targeted upselling
- Cross-selling opportunities
- Account management prioritization

### Customer Service
- Segment-based support levels
- Retention program design
- Churn prevention

### Product Development
- Feature prioritization by segment
- Pricing strategy
- Product bundling

## 🔧 Customization

### Modify Data
Edit data generation in `customer_segmentation.py`:
```python
n_customers = 1000  # Change customer count
# Adjust feature distributions
customers['Age'] = np.random.normal(50, 20, n_customers)
```

### Adjust Clustering
```python
# Change number of clusters
optimal_k = 4

# Modify K-Means parameters
kmeans = KMeans(n_clusters=optimal_k, max_iter=500, random_state=42)
```

### Change RFM Thresholds
```python
# Modify segment definitions
def rfm_segment(score):
    if score >= 14:
        return 'VIP'
    # ... customize segments
```

## 📊 Feature Engineering

Features used for clustering:
- Age, Income (Demographics)
- Tenure, Total Purchases (Loyalty)
- Average Order Value, Purchase Frequency (Behavior)
- Last Purchase Days, Website Visits (Engagement)
- Email Opens, Support Tickets (Interaction)

## 🎓 Learning Outcomes

This project demonstrates:
- ✅ Customer segmentation techniques
- ✅ Clustering algorithm implementation
- ✅ RFM analysis methodology
- ✅ Cluster quality evaluation
- ✅ Business intelligence insights
- ✅ Data visualization best practices
- ✅ Production-ready code structure

## 🔐 Data Privacy

All data is synthetically generated for demonstration purposes. No real customer data is used.

## 📝 License

This project is open source and available under the MIT License.

## 👤 Author

**Najm Alsanami**
- GitHub: [@NajmAlsanami](https://github.com/NajmAlsanami)
- LinkedIn: [Najm Alsanami](https://www.linkedin.com/in/najm-alsanami)

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report issues
- Suggest improvements
- Submit pull requests
- Share feedback

## 📞 Contact

For questions or collaboration opportunities, please reach out through:
- GitHub Issues
- LinkedIn Message
- Email

## 🙏 Acknowledgments

This project demonstrates practical applications of:
- Scikit-learn clustering documentation
- RFM analysis best practices
- Customer segmentation strategies
- Data visualization principles

---

**Last Updated**: April 2026  
**Version**: 1.0.0  
**Status**: Production Ready ✅
