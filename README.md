# 💳 AI Expense Fraud Detection System

## Project Overview
This project is a functional AI Prototype developed for the **AI Solution Development & Prototyping** term project. It addresses the real-world problem of corporate financial leakage by detecting fraudulent expense claims. The system uses a **Hybrid Detection Engine** that combines Machine Learning (Predictive Analytics) with business-logic rules to flag suspicious transactions.

##  Project Structure
According to the repository organization:
* **app.py**: The main entry point. A web-based interactive dashboard built with Streamlit.
* **fraud_detection.py**: A CLI-based version of the detection logic for terminal use.
* **employees.csv**: Contains employee master data (IDs, Departments, and Average Monthly Expenses) used for rule-based validation.
* **expenses.csv**: Historical dataset containing labeled data (is_fraud 0 or 1) used to train the AI model.
* **environment.yml**: Configuration file for setting up the Conda environment.
* **README.md**: Full project documentation and setup guide.

##  Key Features
* **Machine Learning Classification**: Uses a `LogisticRegression` model trained on features like amount, category, and day of the month to predict fraud probability.
* **Rule-Based Anomaly Detection**: 
    1. Flags claims exceeding **200%** of the employee's historical average monthly expense.
    2. Flags "Electronics" purchases made within the first **5 days** of the month as unusual timing.
* **Interactive Dashboard**: A user-friendly interface for HR/Finance teams to input claim details and receive instant verdicts with specific "Reasoning".



##  Installation & Setup

1. **Clone the Repository**:
   ```bash
   git clone [https://github.com/yourusername/AI_EXPENSE_FRAUD_PROJECT.git](https://github.com/yourusername/AI_EXPENSE_FRAUD_PROJECT.git)
   cd AI_EXPENSE_FRAUD_PROJECT
Install Dependencies: Ensure you have Python 3.10+ installed. Install the required libraries via pip:

Bash
pip install pandas scikit-learn streamlit
- How to Run
Option 1: Web Interface (Streamlit)
This is the recommended way to view the project prototype.

- Bash
streamlit run app.py
Option 2: Terminal Version (CLI)
For quick testing directly in your VS Code terminal.

Bash
python fraud_detection.py
- Technical Methodology
Data Preprocessing: Categorical data (Food, Travel, etc.) is converted to numerical values using LabelEncoder.

AI Model: The system implements LogisticRegression from the Scikit-Learn library.

Decision Logic: An expense is flagged if either the ML model predicts fraud or any of the business rules are violated.

- Tech Stack
Language: Python 3.10

Libraries: Pandas, Scikit-Learn

UI Framework: Streamlit

- AI Usage Declaration
As per course guidelines, AI tools (like LLMs) were used for:

Generating boilerplate code for the Streamlit UI layout.

Debugging Scikit-Learn LabelEncoder warnings.

Brainstorming "Rule-Based" logic features (e.g., the 2x average expense rule).

Developed by: [Your Name] & [Partner's Name] Course: Artificial Intelligence - Term Project


---

### What to do next?
1. **Update the Names**: Replace `[Your Name]` and `[Partner's Name]` at the bottom.
2. **Check the logic**: Since you have both `app.py` and `fraud_detection.py`, I have included both in the "How to Run" section so your sir can choose whichever he prefers to see.

**Would you like me to help you draft the "Project Proposal" (Phase 1) document based on this code?**