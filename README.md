# BIA Lab 8 – Supervised Learning: Classification

- **Student:** Meryulis Zambrano  
- **Program:** Diploma in Business Intelligence Analyst (BIA) – Willis College  
- **Course:** Introduction to AI – Lesson 8: Supervised Learning – Classification  
- **Assignment:** Lab Activity 8
  
## Objective
Build a Machine Learning model that predicts whether a patient has diabetes from a health dataset (`diabetes.csv`). This is a binary classification problem (Outcome: 1 = diabetic, 0 = non-diabetic).

## Dataset
- `diabetes.csv`: 768 patients, 8 features (Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age) and 1 target (Outcome).

## Steps in the notebook
1. **Load Dataset and EDA**: import libraries, load data, `info()`, `describe()`, check null and zero values, and replace invalid zeros with the mean (Glucose, BloodPressure) or the median (SkinThickness, Insulin, BMI). Histograms, pair plot and heatmaps.
2. **Data Preprocessing**: scaling with `StandardScaler`.
3. **Train/Test Split**: 2/3 train, 1/3 test, `stratify=y`.
4. **Model**: `KNeighborsClassifier`, testing k from 1 to 14 (best k = 11), plus 5-fold cross-validation.
5. **Model Training**: fit the model on the training data.
6. **Model Performance Evaluation**: confusion matrix, classification report, ROC curve and ROC-AUC.
7. **Saving and Loading Model**: `joblib` `dump()` and `load()`, and a prediction for a new patient.
8. **Hyperparameter Optimization**: `GridSearchCV` to find the best `n_neighbors`.

## Results
| Metric | Value |
|---|---|
| Test accuracy (k = 11) | 76.6 % |
| Mean 5-fold CV accuracy (k = 11) | 76.6 % |
| ROC-AUC (k = 11) | 0.82 |
| Grid Search best k | 25 (CV score 77.2 %, test accuracy 74.2 %) |

## Files
- `Lesson_8_lab_sML_classification_Meryulis.ipynb`: notebook with code and outputs
- `Lesson_8_lab_sML_classification_Meryulis.pdf`: notebook exported to PDF with outputs
- `diabetes.csv`: dataset

## Tools
Python, pandas, NumPy, Matplotlib, Seaborn, missingno, mlxtend, scikit-learn, joblib – Google Colab / Jupyter.
