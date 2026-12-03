import streamlit as st
import pandas as pd
import joblib
from huggingface_hub import hf_hub_download

model_path = hf_hub_download(
    repo_id = "Rehan-analytics/customer-churn-model",
    filename = "Churn_model_Compressed.pkl"
)

model_data = joblib.load(model_path)

model = model_data["Model"]
features = model_data["Features"]
threshold = model_data["Threshold"]

st.title("Customr Churn Prediction System")
st.caption("Machine Learning Based Customer Retention Analysis")
st.divider()
st.write("Enter the customer's details below to predict the possibility of churn")


threshold = model_data["Threshold"]


st.header("Customer Details")
st.subheader("Personal Information")


st.write("Basic customer information")
age = st.number_input("Age" , min_value=18 , max_value=100 , value=30)
tenure = st.number_input("Tenure" , min_value= 0 , max_value=100 , value=12)
monthly_charges = st.number_input("MonthlyCharges" , min_value=0.0 , value=50.0)
total_charges = st.number_input("TotalCharges" , min_value=0.0 , value=600.0)

gender = st.selectbox(
    "Gender" ,
    ["Female" , "Male" , "Others"]
)

contract = st.selectbox(
    "Contract" , ["Month-to-month" , "One year" , "Two year"]
)

payment_method = st.selectbox(
    "Payment Method" , ["Bank transfer" , "Credit card" , "Electronic check" , "Mailed check"]
)

input_data = pd.DataFrame(0, index=[0],columns=features)

input_data["Age"] = age
input_data["Tenure"] = tenure
input_data["MonthlyCharges"] = monthly_charges
input_data['TotalCharges'] = total_charges

input_data["Gender_" + gender] = 1
input_data["Contract_" + contract] = 1
input_data["PaymentMethod_" + payment_method] = 1

st.write("Customer Input Data:" , input_data)


if st.button("Predict churn"):

    probability = model.predict_proba(input_data)[0][1]

    if probability >= threshold:
        st.metric("Churn Probability" , f"{probability*100:2f}%")
        st.caption("This prediction is based on the trained Random Forest model. ")
        st.error("Customer is likely to Churn")

    else:
        st.success("Customer is Not likely to Churn")
        st.metric("Churn Probability" , f"{probability*100:2f}%")
        st.caption("This prediction is based on the trained Random Forest model. ")

        