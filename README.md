# Implementation-of-K-Means-Clustering-for-Customer-Segmentation
# AIM:
To write a program to implement the K Means Clustering for Customer Segmentation.

# Equipments Required:
Hardware – PCs
Anaconda – Python 3.7 Installation / Jupyter notebook
# Algorithm
Import the required Python libraries.
Load the Mall Customers dataset using Pandas.
Select Annual Income and Spending Score features.
Apply feature scaling using StandardScaler.
Initialize the K-Means algorithm with 5 clusters.
Fit the K-Means model to the dataset.
Predict the cluster labels for each customer.
Visualize the customer segments using a scatter plot.
Display the clusters and their centroids.
# Program:
Program to implement the K Means Clustering for Customer Segmentation.
# Developed by: SHARIKA R
# RegisterNumber:  212223230204

```
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load the dataset
data = pd.read_csv("Mall_Customers.csv")
data.head()

# Select Annual Income and Spending Score
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]
X.head()

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply K-Means Clustering
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
y_kmeans = kmeans.fit_predict(X_scaled)

data['Cluster'] = y_kmeans

# Visualize the clusters
plt.figure(figsize=(8, 6))

plt.scatter(
    X['Annual Income (k$)'],
    X['Spending Score (1-100)'],
    c=y_kmeans,
    cmap='rainbow',
    s=50
)

centers = scaler.inverse_transform(kmeans.cluster_centers_)

plt.scatter(
    centers[:, 0],
    centers[:, 1],
    color='black',
    marker='X',
    s=200,
    label='Centroids'
)

plt.title('K-Means Clustering for Customer Segmentation')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend()
plt.show()

# Display customer segmentation results
print("Customer Segmentation Results:")
print(data[['CustomerID',
            'Annual Income (k$)',
            'Spending Score (1-100)',
            'Cluster']].head(10))

# Count customers in each cluster
print("Number of Customers in Each Cluster:")
print(data['Cluster'].value_counts().sort_index())
```
# Output:
<img width="753" height="216" alt="image" src="https://github.com/user-attachments/assets/809a96e7-ddbb-4fc2-be00-b6738b2643cb" />

<img width="487" height="220" alt="image" src="https://github.com/user-attachments/assets/6e06276b-77c2-498a-bf10-9715ea24ee81" />

<img width="792" height="606" alt="image" src="https://github.com/user-attachments/assets/8b4870a3-b02e-4552-8a6a-f2d930711aae" />

<img width="742" height="330" alt="image" src="https://github.com/user-attachments/assets/33f8b4eb-5881-4418-bf9d-a661c33e0fb8" />

<img width="422" height="217" alt="image" src="https://github.com/user-attachments/assets/23d55a8a-3969-419e-b0ae-ceda07b11feb" />

# Result:
Thus the program to implement the K Means Clustering for Customer Segmentation is written and verified using python programming.
