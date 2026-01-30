# ---------------- IMPORT LIBRARIES ---------------- #
import streamlit as st  # For interactive web app
import pandas as pd  # For data handling
from sklearn.linear_model import LogisticRegression  # ML model
from sklearn.preprocessing import LabelEncoder  # Encode categories

# ---------------- STREAMLIT PAGE CONFIG ---------------- #
st.set_page_config(
    page_title="AI Expense Fraud Detection",
    page_icon="💳",
    layout="centered"
)

# ---------------- CUSTOM CSS ---------------- #
st.markdown("""
<style>
.main {background-color: #f8fafc;}
h1 {color: #1e3a8a; text-align: center;}
.stButton>button {
    background-color: #2563eb; color: white; border-radius: 8px;
    height: 45px; width: 100%; font-size: 16px;
}
.stButton>button:hover {background-color: #1e40af;}
.card {
    background-color: white; padding: 20px; border-radius: 10px;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.05);
}
</style>
""", unsafe_allow_html=True)

# ---------------- PAGE TITLE ---------------- #
st.title("💳 AI Expense Fraud Detection System")
st.write("A smart system to detect fraudulent employee expense claims.")

# ---------------- LOAD DATA ---------------- #
employees = pd.read_csv("employees.csv")  # Employee info with avg_monthly_expense
expenses = pd.read_csv("expenses.csv")    # Expense records including fraud labels

# ---------------- MODEL TRAINING ---------------- #
le = LabelEncoder()
expenses['category_encoded'] = le.fit_transform(expenses['category'])

X = expenses[['amount', 'category_encoded', 'day']]
y = expenses['is_fraud']

model = LogisticRegression(max_iter=500)
model.fit(X, y)

# ---------------- INPUT CARD ---------------- #
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("📝 Enter Expense Details")

emp_id = st.text_input("Employee ID (3–5 digits)")
amount = st.number_input("Expense Amount", min_value=0.0)
category = st.selectbox("Expense Category", le.classes_)
day = st.number_input("Day of Month", min_value=1, max_value=31)

st.markdown('</div>', unsafe_allow_html=True)

# ---------------- BUTTON & PREDICTION ---------------- #
if st.button("🔍 Check Expense"):

    # ---------------- INPUT VALIDATION ---------------- #
    if not emp_id.isdigit() or not (3 <= len(emp_id) <= 5):
        st.error("❌ Invalid Employee ID format")
    elif int(emp_id) not in employees['employee_id'].values:
        st.error("❌ Employee record not found")
    else:
        emp_id = int(emp_id)

        # Encode category
        cat_encoded = le.transform([category])[0]

        # Create DataFrame for prediction to avoid sklearn warning
        new_data = pd.DataFrame([[amount, cat_encoded, day]],
                                columns=['amount', 'category_encoded', 'day'])
        ml_prediction = model.predict(new_data)[0]

        # ---------------- RULE-BASED CHECKS ---------------- #
        emp_avg = employees.loc[employees['employee_id'] == emp_id, 'avg_monthly_expense'].values[0]
        reasons = []

        # Rule 1: Expense > 2x average
        if amount > emp_avg * 2:
            reasons.append("Claimed amount is significantly higher than employee's average expense")

        # Rule 2: Electronics at start of month
        if category.lower() == "electronics" and day <= 5:
            reasons.append("Electronics expense at an unusual time")

        # Add ML prediction reason if flagged
        if ml_prediction == 1:
            reasons.append("ML model predicted this expense as fraudulent")

        st.markdown("<br>", unsafe_allow_html=True)

        # ---------------- DISPLAY RESULTS ---------------- #
        if ml_prediction == 1 or len(reasons) > 0:
            st.error(f"⚠ Fraudulent Expense Detected for Employee {emp_id}")
            st.write("### Reason(s):")
            for r in reasons:
                st.write("•", r)
        else:
            st.success(f"✅ Expense Approved for Employee {emp_id}")
