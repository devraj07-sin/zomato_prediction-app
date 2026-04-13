import streamlit as st
import numpy as np
from sklearn.linear_model import LinearRegression
import pandas as pd

@st.cache_resource
def load_model():
    df = pd.read_csv("zomato.csv", encoding='latin1')

    df['Has Online delivery'] = df['Has Online delivery'].map({'Yes':1, 'No':0})
    df['Has Table booking'] = df['Has Table booking'].map({'Yes':1, 'No':0})

    X = df[['Average Cost for two','Price range','Votes','Has Online delivery','Has Table booking']]
    y = df['Aggregate rating']

    model = LinearRegression()
    model.fit(X, y)
    
    return model

model = load_model()

st.title("Zomato Rating Predictor")

cost = st.number_input("Average Cost for two", min_value=0)
price = st.number_input("Price Range (1-4)", min_value=1, max_value=4)
votes = st.number_input("Votes", min_value=0)
online = st.selectbox("Online Delivery", ["No","Yes"])
table = st.selectbox("Table Booking", ["No","Yes"])

# Convert to numeric
online = 1 if online == "Yes" else 0
table = 1 if table == "Yes" else 0

if st.button("Predict"):
    prediction = model.predict([[cost, price, votes, online, table]])

    # Clamp value between 0–5
    prediction = max(0, min(5, prediction[0]))

    st.success(f"Predicted Rating: {prediction:.2f}")