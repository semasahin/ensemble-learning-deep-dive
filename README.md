# Bagging, Boosting, and Voting: A Deep Dive into Ensemble Learning

This repository contains the code implementations from my Medium article:  
[Bagging, Boosting, and Voting: A Deep Dive into Ensemble Learning](https://medium.com/@semasahin934/bagging-boosting-ve-voting-y%C3%B6ntemleriyle-ensemble-%C3%B6%C4%9Frenmeye-derinlemesine-bak%C4%B1%C5%9F-094f5eac7993)

The goal of this project is to practically examine and compare various ensemble learning approaches on the standard Iris dataset to demonstrate how they can improve generalization performance compared to individual machine learning models.

## Evaluated Models
The script evaluates the following classification models using **Stratified K-Fold Cross Validation (k=5)** and the **Macro F1 Score**:
- **Bagging:** Random Forest
- **Boosting:** AdaBoost, Gradient Boosting, XGBoost, CatBoost
- **Individual Classifiers:** Naive Bayes, Support Vector Machines (SVM)
- **Voting:** Soft Voting Classifier (combining RF, AdaBoost, XGBoost, CatBoost, SVM, and Naive Bayes)

## Prerequisites
You need the following Python libraries to run the script. You can install them using pip:
```bash
pip install numpy pandas scikit-learn xgboost catboost
```

## Usage
Simply run the Python script to see the performance of each model printed to your console:
```bash
python ensemble_learning.py
```
