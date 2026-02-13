
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title="Customer Churn Professional Dashboard", layout="wide")

st.title("📊 Customer Churn Prediction - Professional Dashboard")
st.markdown("End-to-End Machine Learning Dashboard (Python 3.13 Compatible)")

# ---------------------
# Generate Dataset
# ---------------------
@st.cache_data
def load_data():
    np.random.seed(42)
    data = pd.DataFrame({
        "tenure": np.random.randint(1, 60, 500),
        "monthly_charges": np.random.uniform(20, 120, 500),
        "support_calls": np.random.randint(0, 10, 500),
        "contract_type": np.random.randint(0, 2, 500),
        "churn": np.random.randint(0, 2, 500)
    })
    return data

data = load_data()

# ---------------------
# Sidebar Filters
# ---------------------
st.sidebar.header("🔎 Filter Data")

min_tenure = st.sidebar.slider("Minimum Tenure", 1, 60, 1)
filtered_data = data[data["tenure"] >= min_tenure]

# ---------------------
# KPI Metrics
# ---------------------
st.subheader("📌 Key Metrics")

col1, col2, col3 = st.columns(3)

col1.metric("Total Customers", len(filtered_data))
col2.metric("Churn Rate (%)", round(filtered_data["churn"].mean() * 100, 2))
col3.metric("Avg Monthly Charges", round(filtered_data["monthly_charges"].mean(), 2))

# ---------------------
# Dataset Preview
# ---------------------
st.subheader("📋 Dataset Preview")
st.dataframe(filtered_data.head(10))

# ---------------------
# Model Training
# ---------------------
X = filtered_data.drop("churn", axis=1)
y = filtered_data["churn"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

st.subheader("🤖 Model Performance")
st.success(f"Model Accuracy: {round(accuracy*100,2)}%")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
st.write("Confusion Matrix")
st.dataframe(pd.DataFrame(cm, columns=["Predicted No", "Predicted Yes"], index=["Actual No", "Actual Yes"]))

# Classification Report
st.write("Classification Report")
st.text(classification_report(y_test, y_pred))

# ---------------------
# Visualizations
# ---------------------
st.subheader("📈 Data Visualizations")

# 1 Churn Distribution
fig1 = plt.figure()
filtered_data["churn"].value_counts().plot(kind="bar")
st.pyplot(fig1)

# 2 Tenure Distribution
fig2 = plt.figure()
plt.hist(filtered_data["tenure"], bins=20)
st.pyplot(fig2)

# 3 Monthly Charges Distribution
fig3 = plt.figure()
plt.hist(filtered_data["monthly_charges"], bins=20)
st.pyplot(fig3)

# 4 Tenure vs Monthly Charges
fig4 = plt.figure()
plt.scatter(filtered_data["tenure"], filtered_data["monthly_charges"])
plt.xlabel("Tenure")
plt.ylabel("Monthly Charges")
st.pyplot(fig4)

# ---------------------
# Prediction Section
# ---------------------
st.subheader("🔮 Predict New Customer Churn")

col1, col2 = st.columns(2)

with col1:
    tenure = st.slider("Tenure (months)", 1, 60, 12)
    monthly = st.slider("Monthly Charges", 20.0, 120.0, 60.0)

with col2:
    support = st.slider("Support Calls", 0, 10, 2)
    contract = st.selectbox("Contract Type (0=Month-to-Month, 1=Yearly)", [0, 1])

if st.button("Predict"):
    prediction = model.predict([[tenure, monthly, support, contract]])
    if prediction[0] == 1:
        st.error("⚠ Customer is likely to churn")
    else:
        st.success("✅ Customer is likely to stay")
