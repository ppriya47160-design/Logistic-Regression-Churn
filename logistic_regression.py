import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, roc_curve, auc

# -----------------------------
# Step 1: Load training & testing data
# -----------------------------
train_data = pd.read_csv("churn-bigml-80.csv")
test_data = pd.read_csv("churn-bigml-20.csv")

print("Training Data Shape:", train_data.shape)
print("Testing Data Shape:", test_data.shape)

# -----------------------------
# Step 2: Convert target to binary
# -----------------------------
train_data['Churn'] = train_data['Churn'].map({True: 1, False: 0})
test_data['Churn'] = test_data['Churn'].map({True: 1, False: 0})

# -----------------------------
# Step 3: Drop non-numeric columns
# -----------------------------
cols_to_drop = ['State', 'Area code', 'International plan', 'Voice mail plan']

for col in cols_to_drop:
    if col in train_data.columns:
        train_data.drop(col, axis=1, inplace=True)
        test_data.drop(col, axis=1, inplace=True)

# -----------------------------
# Step 4: Split features & target
# -----------------------------
X_train = train_data.drop('Churn', axis=1)
y_train = train_data['Churn']

X_test = test_data.drop('Churn', axis=1)
y_test = test_data['Churn']

# -----------------------------
# Step 5: Feature scaling
# -----------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# Step 6: Train Logistic Regression
# -----------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# -----------------------------
# Step 7: Coefficients & Odds Ratio
# -----------------------------
coefficients = model.coef_[0]
odds_ratio = np.exp(coefficients)

coef_df = pd.DataFrame({
    'Feature': train_data.drop('Churn', axis=1).columns,
    'Coefficient': coefficients,
    'Odds Ratio': odds_ratio
})

print("\nTop Features Affecting Churn:")
print(coef_df.sort_values(by='Odds Ratio', ascending=False).head())

# -----------------------------
# Step 8: Predictions
# -----------------------------
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# -----------------------------
# Step 9: Evaluation Metrics
# -----------------------------
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# -----------------------------
# Step 10: ROC Curve
# -----------------------------
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Customer Churn Prediction")
plt.legend()
plt.show()
