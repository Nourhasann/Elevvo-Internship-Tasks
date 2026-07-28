# Elevvo Internship Tasks

A collection of machine learning tasks completed during a data science/ML internship, covering regression, clustering, and classification on three different real-world datasets.

## Overview

Each task tackles a distinct ML problem type end-to-end — from data cleaning and exploratory analysis through modeling and evaluation — using classic, well-established techniques appropriate to each problem.

## Tasks

### 📈 Student Score Prediction (`Student_Score_Prediction.ipynb`)
Predicts students' final exam scores from study habits and related factors using regression.
- Cleans missing values (mode imputation for categorical fields) and removes outliers via IQR filtering
- Visualizes feature distributions and a correlation heatmap
- Encodes categorical features and scales numerical ones with `MinMaxScaler`
- Trains and compares **Linear Regression** and **Polynomial Regression** (degree 2)
- Evaluates with MAE, MSE, and R² — Polynomial Regression outperforms the linear baseline

### 🛍️ Customer Segmentation (`customer_segmentation.ipynb`)
Segments mall customers into groups based on income and spending behavior using unsupervised learning.
- Preprocesses and scales customer data (income, spending score, gender)
- Determines the optimal number of clusters via the **Elbow Method** (K=5)
- Applies **K-Means** clustering and visualizes the resulting segments
- **Bonus:** compares against **DBSCAN** clustering, and evaluates both approaches with silhouette scores
- Profiles each cluster by age, income, spending score, and gender distribution

### 💰 Loan Approval Prediction (`Loan_Approval_Prediction.ipynb`)
Predicts whether a loan application will be approved based on applicant and financial details.
- Cleans data and encodes categorical variables
- Scales numerical features and splits into train/test sets
- Balances the imbalanced target class using **SMOTE**
- Trains and compares **Logistic Regression** and **Decision Tree** classifiers
- Evaluates with precision, recall, F1-score, and confusion matrices — prioritizing minimization of false approvals

## Tech Stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `imbalanced-learn (SMOTE)` · `matplotlib` · `seaborn`

## How to Run

1. Clone this repository
2. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn
   ```
3. Each notebook is self-contained — place its corresponding dataset in the working directory and run cells in order:
   - `Student_Score_Prediction.ipynb` → `StudentPerformanceFactors.csv`
   - `customer_segmentation.ipynb` → `Mall_Customers.csv`
   - `Loan_Approval_Prediction.ipynb` → `loan_approval_dataset.csv`
