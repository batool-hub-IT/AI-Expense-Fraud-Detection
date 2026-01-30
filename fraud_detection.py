import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

# ---------------- LOAD DATA ---------------- #
employees = pd.read_csv("employees.csv")
expenses = pd.read_csv("expenses.csv")

# ---------------- MODEL TRAINING ---------------- #
le = LabelEncoder()
expenses['category_encoded'] = le.fit_transform(expenses['category'])

X = expenses[['amount', 'category_encoded', 'day']]
y = expenses['is_fraud']

model = LogisticRegression(max_iter=500)
model.fit(X, y)

print("\n✅ Model trained successfully")
print("Model Accuracy:", round(model.score(X, y)*100,2), "%")

# ---------------- USER INPUT ---------------- #
print("\n📝 Enter new expense details for AI check:")

try:
    emp_id = input("Employee ID (3-5 digits): ").strip()
    if not emp_id.isdigit() or not (3 <= len(emp_id) <= 5):
        raise ValueError("Employee ID must be numeric and 3–5 digits long")
    emp_id = int(emp_id)

    if emp_id not in employees['employee_id'].values:
        print("❌ Employee record not found. Please contact HR.")
        exit()

    amount = float(input("Expense Amount: "))
    if amount <= 0:
        raise ValueError("Expense amount must be positive")

    category = input(f"Category ({', '.join(le.classes_)}): ").strip().capitalize()
    if category not in le.classes_:
        raise ValueError("Invalid category entered")

    day = int(input("Day of month (1-31): "))
    if day < 1 or day > 31:
        raise ValueError("Invalid day entered")

except ValueError as e:
    print("\n❌ Invalid input:", e)
    exit()

# ---------------- FRAUD PREDICTION ---------------- #
cat_encoded = le.transform([category])[0]

# Use DataFrame to avoid warning
new_data = pd.DataFrame([[amount, cat_encoded, day]], columns=['amount', 'category_encoded', 'day'])
ml_prediction = model.predict(new_data)[0]

# ---------------- RULE-BASED CHECKS ---------------- #
emp_avg = employees.loc[employees['employee_id']==emp_id, 'avg_monthly_expense'].values[0]
reasons = []

if amount > emp_avg * 2:
    reasons.append("Claimed amount is significantly higher than employee's average expense")

if category.lower() == "electronics" and day <= 5:
    reasons.append("Electronics expenses are unusual at the start of the month")

# ---------------- FINAL DECISION ---------------- #
# Combine ML prediction + rule-based checks
if ml_prediction == 1 or len(reasons) > 0:
    print("\n---------------- RESULT ----------------")
    print(f"⚠ Fraudulent Expense Detected for Employee {emp_id}")
    print("Reason(s):")
    # Include ML prediction reason
    if ml_prediction == 1:
        reasons.append("ML model predicted this expense as fraudulent")
    for r in reasons:
        print("-", r)
else:
    print("\n---------------- RESULT ----------------")
    print(f"✅ Expense Approved for Employee {emp_id}")
