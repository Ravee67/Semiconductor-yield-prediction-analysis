# 🧪 Semiconductor Yield Prediction using Machine Learning
A complete end-to-end machine learning project for predicting **Pass/Fail yield** in semiconductor manufacturing using **sensor signal data** containing 591+ features.  
This repository includes exploratory data analysis, preprocessing, feature engineering, predictive modeling, hyperparameter tuning, evaluation, and saving the final optimized model for deployment.

---

## 📌 **Project Overview**
Modern semiconductor fabrication processes are monitored using hundreds of real-time sensors that capture electrical, thermal, and chemical variations during production.  
These signals are crucial for understanding product quality — but not all signals are equally informative. Many include noise, irrelevant patterns, or redundant information.

This project focuses on:

- Predicting **Pass (0)** / **Fail (1)** yield outcomes  
- Identifying **which signals matter the most**  
- Reducing dimensionality to improve model performance  
- Building robust machine learning pipelines optimized with GridSearchCV  
- Deploying the best-performing classifier for real-world use  

---

## 📊 **Dataset Description**
- **Total samples:** 1567  
- **Total features:** 591 numeric sensor signals (after cleaning)  
- **Target variable:**  
  - `0` → Pass  
  - `1` → Fail  
- **Characteristics:**
  - High-dimensional dataset  
  - Contains missing values  
  - Imbalanced target distribution  
  - Contains timestamp field used for time-based analysis  

---

## 🛠️ **Technologies & Libraries Used**
- **Python 3.x**
- **Pandas, NumPy**
- **Matplotlib, Seaborn**
- **Scikit-learn**
- **Imbalanced-learn (SMOTE)**
- **Joblib**
- **Jupyter Notebook**

---

## 🔍 **1. Exploratory Data Analysis (EDA)**
The following analyses were performed:

### **Univariate Analysis**
- Distribution of sensor values  
- Detection of skewness and outliers  
- Target distribution visualization  

### **Bivariate Analysis**
- Feature–target correlations  
- Top correlated signals visualized using boxplots  

### **Multivariate Analysis**
- PCA visualizations  
- Correlation heatmaps  
- Pair-plots of top features  

This helped identify patterns, important sensors, and potential sources of noise.

---

## 🧹 **2. Data Cleaning**
Key steps:

- Handling missing values  
- Dropping columns with high missing percentage  
- Removing zero-variance features  
- Parsing and extracting date/time features  
- Median imputation for numeric data  
- Setting target mapping (`-1 → 0`, `1 → 1`)  
- Saving a cleaned dataset for modeling  

---

## ⚙️ **3. Data Pre-processing**
- Separating predictors and target  
- Selecting **numeric-only features** for SMOTE  
- Target balancing using **SMOTE**  
- Train-test split (75% – 25%)  
- Standardization of features with **StandardScaler**  
- Statistical drift analysis to verify split quality  

---

## 🤖 **4. Model Training & Hyperparameter Tuning**
Three supervised learning models were trained:

### **✔ Random Forest Classifier**
- Handles high-dimensional sensor data well  
- Feature importance interpretation  

### **✔ Support Vector Machine (SVM)**
- Excellent performance with scaled features  
- Tested both linear & RBF kernels  

### **✔ Gaussian Naive Bayes**
- Fast baseline model  

### 🔧 **Techniques Used**
- **Stratified 5-Fold Cross-Validation**
- **GridSearchCV** for exhaustive hyperparameter tuning
- **Optional PCA** through pipelines to test dimensionality reduction impact

Each model was evaluated on multiple metrics:

- Accuracy  
- F1-score  
- Precision  
- Recall  
- Confusion Matrix  
- Cross-validation mean & standard deviation  

---

## 🏆 **5. Model Comparison & Selection**
A comparison table was generated showing:

- CV mean F1-score  
- Test accuracy & F1  
- Precision & recall  

The model with the **best F1-score on the test set** (Fail class detection is critical) was selected as the final model.

### **Final Selected Model:**
👉 **<Insert your best model here: RandomForest / SVM / Naive Bayes>**

### Why this model?
- Highest F1-score  
- Good generalization on test data  
- Stable cross-validation performance  
- Interpretable (if RandomForest) or highly accurate (if SVM)  

---

## 💾 **6. Model Saving**
The best model was saved using:

```python
joblib.dump(best_estimator, "best_model_NAME.joblib")
