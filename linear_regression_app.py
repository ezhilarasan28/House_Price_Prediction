"""
House Price Prediction Web App
This script safely runs even if Streamlit is not installed.
If Streamlit exists, it launches the web UI.
If not, it falls back to a console demo so the code will not crash.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# -------------------------------------------------
# Try importing streamlit safely
# -------------------------------------------------
try:
    import streamlit as st 
    STREAMLIT_AVAILABLE = True
except ModuleNotFoundError:
    STREAMLIT_AVAILABLE = False


# -------------------------------------------------
# Sample training dataset
# -------------------------------------------------
data = {
    "Size": [850,900,1200,1500,1700,1100,1000,1400,1600,1300],
    "Bedrooms": [2,2,3,3,4,3,2,3,4,3],
    "Age": [10,8,5,2,1,6,7,3,2,4],
    "Price": [150000,160000,200000,250000,300000,190000,175000,240000,280000,220000]
}


df = pd.DataFrame(data)


# -------------------------------------------------
# Train model
# -------------------------------------------------
X = df[["Size","Bedrooms","Age"]]
y = df["Price"]

model = LinearRegression()
model.fit(X, y)


# -------------------------------------------------
# Prediction helper function
# -------------------------------------------------
def predict_price(size, bedrooms, age):
    input_data = pd.DataFrame({
        "Size": [size],
        "Bedrooms": [bedrooms],
        "Age": [age]
    })
    prediction = model.predict(input_data)
    return prediction[0]


# -------------------------------------------------
# If Streamlit is available -> Launch Web App
# -------------------------------------------------
if STREAMLIT_AVAILABLE:

    st.title("House Price Prediction")
    st.write("Linear Regression Model")

    size = st.number_input("House Size (sqft)", min_value=500, max_value=5000, value=1500)
    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)
    age = st.number_input("House Age", min_value=0, max_value=50, value=5)

    if st.button("Predict Price"):

        price = predict_price(size, bedrooms, age)

        st.success(f"Estimated House Price: ${price:,.2f}")

    st.write("---")
    st.subheader("Model Coefficients")

    coef_df = pd.DataFrame({
        "Feature": X.columns,
        "Coefficient": model.coef_
    })

    st.write(coef_df)


# -------------------------------------------------
# If Streamlit NOT installed -> Run console demo
# -------------------------------------------------
else:

    print("Streamlit is not installed. Running console demo instead.\n")

    size = 2000
    bedrooms = 4
    age = 2

    predicted_price = predict_price(size, bedrooms, age)

    print("Input Example")
    print("Size:", size)
    print("Bedrooms:", bedrooms)
    print("Age:", age)

    print("\nPredicted Price:", round(predicted_price,2))


# -------------------------------------------------
# Basic test cases
# -------------------------------------------------

def test_prediction():

    p1 = predict_price(1500,3,5)
    p2 = predict_price(2000,4,2)

    assert p1 > 0
    assert p2 > p1


if __name__ == "__main__":
    test_prediction()
