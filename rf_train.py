import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder, TargetEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, recall_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

import warnings
warnings.filterwarnings("ignore")

# 1. LOAD DATA 
# Ensure 'credit_card_fraud_dataset.csv' is in the same folder as this script
df = pd.read_csv('credit_card_fraud_dataset.csv') 

# 2. FEATURE ENGINEERING & CLEANING
# Drop unnecessary IDs
df = df.drop(columns=['TransactionID', 'MerchantID'])

# Handling the date column
df['TransactionDate'] = pd.to_datetime(df['TransactionDate'])
df['TransactionHour'] = df['TransactionDate'].dt.hour
df['TransactionDay'] = df['TransactionDate'].dt.dayofweek 
df['TransactionMonth'] = df['TransactionDate'].dt.month
df['IsWeekend'] = df['TransactionDay'].apply(lambda x: 1 if x >= 5 else 0)
df = df.drop('TransactionDate', axis=1)

# 3. SPLIT DATA
X = df.drop('IsFraud', axis=1)
y = df['IsFraud']

# Stratify=y ensures the 1% fraud is distributed equally in train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. DEFINE PREPROCESSING
numeric_features = ['Amount', 'TransactionHour', 'TransactionDay', 'TransactionMonth', 'IsWeekend']
low_cardinality = ['TransactionType']
high_cardinality = ['Location']

preprocessor = ColumnTransformer(transformers=[
    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='median')), 
        ('scaler', StandardScaler())
    ]), numeric_features),
    ('cat_low', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')), 
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ]), low_cardinality),
    ('cat_high', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')), 
        ('encoder', TargetEncoder(smooth='auto'))
    ]), high_cardinality)
])

# 5. HYPERPARAMETER TUNING (Randomized Search)
rf_tune_pipeline = ImbPipeline([
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=42)),
    ('model', RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=-1))
])

param_dist = {
    'model__n_estimators': [100, 200, 300],
    'model__max_depth': [10, 20, None],
    'model__min_samples_split': [2, 5, 10],
    'model__min_samples_leaf': [1, 2, 4]
}

print("Starting Randomized Search...")
search = RandomizedSearchCV(
    rf_tune_pipeline, param_distributions=param_dist, 
    n_iter=10, cv=3, scoring='recall', n_jobs=-1, random_state=42
)
search.fit(X_train, y_train)

# Extract best parameters
best_params = {k.replace('model__', ''): v for k, v in search.best_params_.items()}
print(f"🏆 Best Dials Found: {best_params}")

# 6. TRAIN FINAL PIPELINE
final_direct_pipe = ImbPipeline([
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=42)),
    ('model', RandomForestClassifier(**best_params, class_weight='balanced', n_jobs=-1, random_state=42))
])

print("⏳ Training Final Pipeline with optimized settings...")
final_direct_pipe.fit(X_train, y_train)

# 7. EVALUATION
CUSTOM_THRESHOLD = 0.50
y_probs = final_direct_pipe.predict_proba(X_test)[:, 1]
y_pred = (y_probs >= CUSTOM_THRESHOLD).astype(int)

# Plot Final Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Safe', 'Fraud'])
disp.plot(cmap='Blues', values_format='d')
plt.title(f"Final Model Performance (Threshold: {CUSTOM_THRESHOLD})")
plt.grid(False)
plt.show()

print("="*40)
print(f"✅ Final Fraud Catch Rate (Recall): {recall_score(y_test, y_pred)*100:.2f}%")
print("="*40)

# 8. SAVE MODEL
joblib.dump(final_direct_pipe, 'fraud_detection_ai.joblib')
print("\n📂 Success! Model saved as 'fraud_detection_ai.joblib'")