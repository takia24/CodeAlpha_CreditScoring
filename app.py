from flask import Flask, request, render_template
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load model
data = pickle.load(open('model.pkl', 'rb'))
model = data["model"]
columns = data["columns"]

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict_form', methods=['POST'])
def predict_form():
    try:
        input_df = pd.DataFrame([np.zeros(len(columns))], columns=columns)

        # =====================
        # USER INPUT
        # =====================
        age = float(request.form['age'])
        loan = float(request.form['loan_amount'])
        duration = float(request.form['duration'])
        installment = float(request.form['installment'])
        residence = float(request.form['residence'])
        credits = float(request.form['credits'])
        dependents = float(request.form['dependents'])

        # =====================
        # NUMERIC FEATURES
        # =====================
        input_df['age'] = age
        input_df['credit_amount'] = loan
        input_df['duration_in_month'] = duration
        input_df['installment_as_income_perc'] = installment
        input_df['present_res_since'] = residence
        input_df['credits_this_bank'] = credits
        input_df['people_under_maintenance'] = dependents

        # =====================
        # DROPDOWN FEATURES
        # =====================
        account = request.form['account']
        purpose = request.form['purpose']
        housing = request.form['housing']

        if account in columns:
            input_df[account] = 1
        if purpose in columns:
            input_df[purpose] = 1
        if housing in columns:
            input_df[housing] = 1

        # =====================
        # DEFAULT FEATURE
        # =====================
        if 'savings_unknown/ no savings account' in columns:
            input_df['savings_unknown/ no savings account'] = 1

        # =====================
        # PREDICTION
        # =====================
        prob_bad = model.predict_proba(input_df)[0][1]  # reject probability
        prob_good = 1 - prob_bad

        if prob_bad > 0.4:
            result = "Rejected ❌"
        else:
            result = "Approved ✅"

        reject_conf = round(prob_bad * 100, 2)
        approve_conf = round(prob_good * 100, 2)

        # =====================
        # RISK LEVEL
        # =====================
        if prob_bad > 0.7:
            risk = "High Risk 🔴"
        elif prob_bad > 0.4:
            risk = "Medium Risk 🟡"
        else:
            risk = "Low Risk 🟢"

        # =====================
        # WHY EXPLANATION 🔍
        # =====================
        reasons = []

        if loan > 40000:
            reasons.append("High loan amount")

        if duration > 36:
            reasons.append("Long repayment duration")

        if age < 25:
            reasons.append("Young applicant")

        if credits > 2:
            reasons.append("Multiple existing credits")

        if dependents > 2:
            reasons.append("High number of dependents")

        if residence < 2:
            reasons.append("Low residential stability")

        # 🔥 IMPORTANT FIX
        if result == "Approved ✅":
            if not reasons:
                reasons = ["Stable financial profile"]

        # =====================
        # RETURN
        # =====================
        return render_template(
            'index.html',
            prediction=result,
            reject_conf=reject_conf,
            approve_conf=approve_conf,
            risk=risk,
            reasons=reasons
        )

    except Exception as e:
        return f"Error: {str(e)}"


if __name__ == '__main__':
    app.run(debug=True)