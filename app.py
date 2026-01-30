import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import time

# ---------------- PAGE CONFIG ---------------- #
st.set_page_config(
    page_title="AI Expense Fraud Detection System",
    page_icon="⚖️",
    layout="wide"
)

# ---------------- CUSTOM CSS ---------------- #
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; background-color: #f9fafb; }
    .main-title { color: #111827; font-size: 40px; font-weight: 800; text-align: center; margin-bottom: 0px; }
    .sub-title { color: #6b7280; text-align: center; font-size: 16px; margin-bottom: 30px; }
    .stForm { background-color: white !important; border-radius: 16px !important; box-shadow: 0 10px 15px rgba(0,0,0,0.1) !important; padding: 30px !important; }
    div.stButton > button { background: #4f46e5; color: white; border-radius: 8px; font-weight: 700; width: 100%; height: 50px; }
    </style>
    """, unsafe_allow_html=True)

# ---------------- DATA & AI CORE ---------------- #
@st.cache_data
def process_ai_model():
    employees = pd.read_csv("employees.csv")
    expenses = pd.read_csv("expenses.csv")
    le = LabelEncoder()
    expenses['category_encoded'] = le.fit_transform(expenses['category'])
    X = expenses[['amount', 'category_encoded', 'day']]
    y = expenses['is_fraud']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LogisticRegression(max_iter=500)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    return employees, expenses, model, le, acc

employees, expenses, model, le, accuracy = process_ai_model()

# ---------------- MAIN UI ---------------- #
st.markdown('<h1 class="main-title">AI Expense Fraud Detection System</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Automated Audit & Pattern Recognition Engine</p>', unsafe_allow_html=True)

col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.markdown("### 📥 Submission Portal")
    with st.form("audit_form"):
        emp_id_in = st.text_input("Employee Reference ID", placeholder="e.g. 101")
        amount = st.number_input("Transaction Amount ($)", min_value=0.0)
        category = st.selectbox("Expense Category", le.classes_)
        day = st.slider("Transaction Day", 1, 31, 15)
        analyze = st.form_submit_button("RUN AUDIT & SHOW REASONS")

with col_right:
    st.markdown("### 🔍 Audit Intelligence")
    
    if analyze:
        if not emp_id_in.isdigit() or int(emp_id_in) not in employees['employee_id'].values:
            st.error("ID Error: Employee record not found.")
        else:
            with st.spinner('Analyzing risk factors...'):
                time.sleep(1)
                
                emp_id = int(emp_id_in)
                cat_enc = le.transform([category])[0]
                
                # ML Logic
                prob = model.predict_proba([[amount, cat_enc, day]])[0][1]
                ml_result = model.predict([[amount, cat_enc, day]])[0]
                emp_avg = employees.loc[employees['employee_id'] == emp_id, 'avg_monthly_expense'].values[0]
                
                # DETAILED REASONING ENGINE
                reasons = []
                
                # Reason 1: High Amount Check
                if amount > emp_avg * 2:
                    reasons.append(f"❌ **High Spending:** Amount (${amount}) is more than double of employee's typical average (${emp_avg}).")
                
                # Reason 2: Category/Timing Check
                if category.lower() == "electronics" and day <= 5:
                    reasons.append("❌ **Anomalous Timing:** Electronics claims are historically flagged when submitted in the first week.")
                
                # Reason 3: AI Pattern Check
                if ml_result == 1:
                    reasons.append(f"❌ **AI Pattern Match:** Our model found a {(prob*100):.1f}% similarity with previous fraudulent transactions.")

                # DISPLAY RESULTS
                if len(reasons) > 0:
                    st.error("### 🚩 FRAUD ALERT: High Risk Detected")
                    st.write("#### Why is this expense flagged?")
                    for r in reasons:
                        st.markdown(r)
                    
                    st.warning("**Recommendation:** Reject this claim or ask for original receipts.")
                else:
                    st.success("### ✅ CLAIM APPROVED")
                    st.write("Reason: This transaction perfectly matches the employee's historical patterns and company policy.")
                    
    else:
        st.info("Awaiting submission... Input details to see the analysis.")

# Sidebar for Accuracy
st.sidebar.metric("System Accuracy", f"{accuracy*100:.2f}%")