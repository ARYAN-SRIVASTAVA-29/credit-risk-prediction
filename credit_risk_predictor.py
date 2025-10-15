import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE # Used to handle potential class imbalance

# --- 1. Data Generation (Simulating a Credit Dataset) ---
# In a real-world scenario, you would replace this section with your data loading logic (e.g., pd.read_csv('your_data.csv'))

np.random.seed(42)
n_samples = 2000

# Generating Features
data = {
    'Credit_Score': np.random.randint(500, 850, n_samples), # FICO score range
    'Annual_Income': np.random.normal(70000, 30000, n_samples).clip(min=10000), # Income
    'Loan_Amount': np.random.normal(15000, 10000, n_samples).clip(min=1000), # Loan request size
    'Years_at_Job': np.random.randint(0, 20, n_samples),
    'Debt_to_Income': np.random.uniform(0.05, 0.5, n_samples), # DTI ratio
}

df = pd.DataFrame(data)

# Generating Target Variable (Risk_Flag: 0=Low Risk, 1=High Risk)
# The risk probability is a function of the features. Lower score, higher DTI, lower income -> higher risk
prob_risk = 1 / (1 + np.exp(
    0.01 * (df['Credit_Score'] - 700) +
    0.00001 * (df['Annual_Income'] - 50000) -
    0.00005 * (df['Loan_Amount']) +
    5 * (df['Debt_to_Income'] - 0.3)
))

# Introduce some noise to make it more realistic
prob_risk = np.clip(prob_risk + np.random.normal(0, 0.1, n_samples), 0.05, 0.95)

# Convert probabilities to binary risk flag (1 if probability > 0.5, 0 otherwise)
df['Risk_Flag'] = (prob_risk > 0.5).astype(int)

print(f"Dataset generated with {len(df)} samples.")
print(f"Risk Distribution:\n{df['Risk_Flag'].value_counts(normalize=True).mul(100).round(2)}%")
print("\nFirst 5 rows of the dataset:")
print(df.head())

# --- 2. Data Preparation and Splitting ---

X = df.drop('Risk_Flag', axis=1)
y = df['Risk_Flag']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

print("\nData split complete.")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# --- 3. Feature Scaling ---
# Scaling is crucial for distance-based algorithms and often helps Logistic Regression converge faster.

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- 4. Handling Imbalance (Optional but recommended) ---
# Credit data is often imbalanced (few bad loans). SMOTE can help.

smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)

# --- 5. Model Training (Logistic Regression) ---

# Initialize the model
model = LogisticRegression(solver='liblinear', random_state=42)

# Train the model on the resampled data
print("\nTraining Logistic Regression model...")
model.fit(X_train_resampled, y_train_resampled)
print("Model training complete.")

# --- 6. Model Evaluation ---

# Make predictions on the scaled test set
y_pred = model.predict(X_test_scaled)
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

# 6a. Classification Report
print("\n" + "="*50)
print("CLASSIFICATION REPORT")
print("="*50)
print(classification_report(y_test, y_pred, target_names=['Low Risk (0)', 'High Risk (1)']))

# 6b. ROC AUC Score
roc_auc = roc_auc_score(y_test, y_pred_proba)
print("\n" + "="*50)
print(f"ROC AUC Score: {roc_auc:.4f}")
print("="*50)

# 6c. Confusion Matrix (for detailed error analysis)
cm = confusion_matrix(y_test, y_pred)
print("\nCONFUSION MATRIX:")
print(pd.DataFrame(cm,
                   index=['Actual Low Risk', 'Actual High Risk'],
                   columns=['Predicted Low Risk', 'Predicted High Risk']))

# --- 7. Feature Importance (via coefficients) ---

# Extract and display feature importance (coefficients in Logistic Regression)
feature_names = X.columns
coefficients = pd.Series(model.coef_[0], index=feature_names).sort_values(ascending=False)

print("\n" + "="*50)
print("FEATURE IMPORTANCE (Model Coefficients)")
print("(Higher absolute value means greater impact on risk)")
print("="*50)
print(coefficients)

# Interpretation:
# - Positive coefficient (e.g., Debt_to_Income) means increasing this feature increases the log-odds of being High Risk (1).
# - Negative coefficient (e.g., Credit_Score, Annual_Income) means increasing this feature decreases the log-odds of being High Risk (1).
