import streamlit as st
import pandas as pd
import numpy as np
import joblib



st.set_page_config(
    page_title="Diamond Prediction",
    page_icon="💎"
)


st.title("💎 Diamond Prediction System")



# Load Models

linear_model = joblib.load(
    "linear_model.pkl"
)

logistic_model = joblib.load(
    "logistic_model.pkl"
)

knn_model = joblib.load(
    "knn_model.pkl"
)

nb_model = joblib.load(
    "naive_bayes_model.pkl"
)


scaler = joblib.load(
    "scaler.pkl"
)


linear_columns = joblib.load(
    "linear_columns.pkl"
)


classification_columns = joblib.load(
    "classification_columns.pkl"
)



# Select Model

model_name = st.selectbox(
    "Select Model",
    [
        "Linear Regression",
        "Logistic Regression",
        "KNN",
        "Naive Bayes"
    ]
)



st.header("Enter Diamond Details")



carat = st.number_input(
    "Carat",
    value=1.0
)


depth = st.number_input(
    "Depth",
    value=60.0
)


table = st.number_input(
    "Table",
    value=55.0
)


x = st.number_input(
    "Length X",
    value=5.0
)


y = st.number_input(
    "Width Y",
    value=5.0
)


z = st.number_input(
    "Height Z",
    value=3.0
)


price = st.number_input(
    "Price",
    value=5000
)



if st.button("Predict"):


    data = pd.DataFrame(
        [
            {
                "carat":carat,
                "depth":depth,
                "table":table,
                "x":x,
                "y":y,
                "z":z,
                "price":price
            }
        ]
    )



    if model_name == "Linear Regression":


        input_data = data[linear_columns]


        prediction = linear_model.predict(
            input_data
        )


        st.success(
            f"Predicted Diamond Price: ₹ {prediction[0]:,.2f}"
        )



    else:


        input_data = data[classification_columns]


        scaled_data = scaler.transform(
            input_data
        )


        if model_name == "Logistic Regression":

            result = logistic_model.predict(
                scaled_data
            )


        elif model_name == "KNN":

            result = knn_model.predict(
                scaled_data
            )


        else:

            result = nb_model.predict(
                scaled_data
            )



        if result[0] == 1:

            st.success(
                "Diamond Category: High Value Diamond"
            )

        else:

            st.warning(
                "Diamond Category: Low Value Diamond"
            )