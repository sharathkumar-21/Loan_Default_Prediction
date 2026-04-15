from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import pickle
import sqlite3

app = Flask(__name__)

# Load model and columns
with open('loan_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('columns.pkl', 'rb') as f:
    columns = pickle.load(f)

# DB setup
def init_db():
    conn = sqlite3.connect('predictions.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY,
        user_id TEXT,
        age INTEGER,
        income INTEGER,
        loan_amount INTEGER,
        credit_score INTEGER,
        months_employed INTEGER,
        num_credit_lines INTEGER,
        interest_rate REAL,
        loan_term INTEGER,
        dti_ratio REAL,
        education TEXT,
        employment_type TEXT,
        marital_status TEXT,
        has_mortgage TEXT,
        has_dependents TEXT,
        loan_purpose TEXT,
        has_co_signer TEXT,
        prediction INTEGER
    )''')
    conn.commit()
    conn.close()

init_db()

@app.route('/')
def dashboard():
    return render_template('dashboard.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        user_id = request.form['user_id']
        age = int(request.form['age'])
        income = int(request.form['income'])
        loan_amount = int(request.form['loan_amount'])
        credit_score = int(request.form['credit_score'])
        months_employed = int(request.form['months_employed'])
        num_credit_lines = int(request.form['num_credit_lines'])
        interest_rate = float(request.form['interest_rate'])
        loan_term = int(request.form['loan_term'])
        dti_ratio = float(request.form['dti_ratio'])
        education = request.form['education']
        employment_type = request.form['employment_type']
        marital_status = request.form['marital_status']
        has_mortgage = request.form['has_mortgage']
        has_dependents = request.form['has_dependents']
        loan_purpose = request.form['loan_purpose']
        has_co_signer = request.form['has_co_signer']

        # Create df
        data = {
            'Age': [age],
            'Income': [income],
            'LoanAmount': [loan_amount],
            'CreditScore': [credit_score],
            'MonthsEmployed': [months_employed],
            'NumCreditLines': [num_credit_lines],
            'InterestRate': [interest_rate],
            'LoanTerm': [loan_term],
            'DTIRatio': [dti_ratio],
            'Education': [education],
            'EmploymentType': [employment_type],
            'MaritalStatus': [marital_status],
            'HasMortgage': [has_mortgage],
            'HasDependents': [has_dependents],
            'LoanPurpose': [loan_purpose],
            'HasCoSigner': [has_co_signer]
        }
        df = pd.DataFrame(data)

        # Apply dummies
        df_dummies = pd.get_dummies(df)

        # Ensure columns match
        for col in columns:
            if col not in df_dummies.columns:
                df_dummies[col] = 0
        df_dummies = df_dummies[columns]

        # Predict
        pred = model.predict(df_dummies)[0]

        # Store in DB
        conn = sqlite3.connect('predictions.db')
        c = conn.cursor()
        c.execute('''INSERT INTO predictions (user_id, age, income, loan_amount, credit_score, months_employed, num_credit_lines, interest_rate, loan_term, dti_ratio, education, employment_type, marital_status, has_mortgage, has_dependents, loan_purpose, has_co_signer, prediction) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                  (user_id, age, income, loan_amount, credit_score, months_employed, num_credit_lines, interest_rate, loan_term, dti_ratio, education, employment_type, marital_status, has_mortgage, has_dependents, loan_purpose, has_co_signer, int(pred)))
        conn.commit()
        conn.close()

        result = "Loan will DEFAULT ❌" if pred == 1 else "Loan will NOT default ✅"
        return render_template('result.html', result=result)

    return render_template('predict.html')

@app.route('/history')
def history():
    conn = sqlite3.connect('predictions.db')
    c = conn.cursor()
    c.execute('SELECT id, user_id, prediction FROM predictions ORDER BY id DESC')
    rows = c.fetchall()
    conn.close()
    return render_template('history.html', predictions=rows)

@app.route('/history/<int:pred_id>')
def history_detail(pred_id):
    conn = sqlite3.connect('predictions.db')
    c = conn.cursor()
    c.execute('SELECT * FROM predictions WHERE id = ?', (pred_id,))
    row = c.fetchone()
    conn.close()
    if row:
        columns_db = ['id', 'user_id', 'age', 'income', 'loan_amount', 'credit_score', 'months_employed', 'num_credit_lines', 'interest_rate', 'loan_term', 'dti_ratio', 'education', 'employment_type', 'marital_status', 'has_mortgage', 'has_dependents', 'loan_purpose', 'has_co_signer', 'prediction']
        data = dict(zip(columns_db, row))
        result = "Loan will DEFAULT ❌" if data['prediction'] == 1 else "Loan will NOT default ✅"
        return render_template('history_detail.html', data=data, result=result)
    return "Not found", 404

@app.route('/delete/<int:pred_id>', methods=['POST'])
def delete_prediction(pred_id):
    conn = sqlite3.connect('predictions.db')
    c = conn.cursor()
    c.execute('DELETE FROM predictions WHERE id = ?', (pred_id,))
    conn.commit()
    conn.close()
    return redirect(url_for('history'))

if __name__ == '__main__':
    app.run(debug=True)