import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset
df = pd.read_csv("Loan_default.csv")

print(list(df.columns))
for col in df.columns:
    print(col, ":", df[col].unique())