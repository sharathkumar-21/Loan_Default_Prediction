import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset
df = pd.read_csv("Loan_default.csv")

# 2. Define target column
target_col = df.columns[-1]

# 3. Input (X) and Target (y)
X = df.drop(columns=[target_col])
y = df[target_col]

# 4. Handle missing values
X = X.fillna(0)

# 5. Convert categorical columns
X = pd.get_dummies(X)

# 🔥 Save columns (important)
with open("columns.pkl", "wb") as f:
    pickle.dump(X.columns, f)

# 6. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Model with balanced class weights
model = RandomForestClassifier(
    n_estimators=100, 
    random_state=42,
    class_weight='balanced'  # This gives more weight to minority class (defaults)
)

# 8. Train
model.fit(X_train, y_train)

# 🔥 Save model
with open("loan_model.pkl", "wb") as f:
    pickle.dump(model, f)

# 9. Predict
y_pred = model.predict(X_test)

# 10. Evaluate
print("Accuracy:", accuracy_score(y_test, y_pred) * 100)
print("\nReport:\n", classification_report(y_test, y_pred))