# Retail & Warehouse Sales Classification

## Objective
Developed a classification system to categorize retail and warehouse sales into Low, Medium, and High segments using multiple ML models.

## Tools & Technologies
- Python (Pandas, NumPy, Scikit-learn)
- Seaborn & Matplotlib for visualization
- Jupyter Notebook

## Models Trained & Results
| Model | Accuracy |
|-------|----------|
| Gradient Boosting | 87% |
| Random Forest | 85% |
| Logistic Regression | 73% |
| KNN (k=5) | 58% |
| Naive Bayes | 42% |
| HistGradientBoosting | Tuned |

## Methodology
1. Loaded retail and warehouse sales dataset
2. EDA — null value analysis, duplicate detection, data type inspection
3. Handled missing values (median for numerics, "Unknown" for categoricals)
4. Outlier detection and removal using IQR method
5. Label encoding of categorical variables
6. Binned target variable into Low/Medium/High using quantile-based discretization
7. 80/20 train-test split
8. Trained and compared 6 classification models
9. Hyperparameter tuning on top 2 models (Random Forest & Gradient Boosting)
10. Evaluated using accuracy, precision, recall, F1-score, and classification heatmaps

## Key Findings
- Gradient Boosting achieved the highest accuracy (87%) by capturing complex non-linear relationships
- Random Forest performed consistently well (85%) with strong robustness to outliers
- Simpler models (KNN, Naive Bayes) struggled with the complexity of the dataset
- Hyperparameter tuning improved top model performance further# retail-sales-classification
ML classification of retail sales into Low/Medium/High categories — 6 models compared, Gradient Boosting achieved 87% accuracy
