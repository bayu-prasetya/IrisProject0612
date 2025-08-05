import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Page Configuration
st.set_page_config(layout="centered", page_title="Iris Classification", page_icon=":cherry_blossom:")

# Load Model
model = joblib.load("model.joblib")

# Get Prediction Function
def get_prediction(data:pd.DataFrame, model):
    """Get Prediction

    Args:
        data (pd.DataFrame): dataframe
        model : model classifier
    """
    prediction = model.predict(data)
    predict_prob = model.predict_proba(data)

    map_label = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}
    prediction_label = map(lambda x: map_label[x], list(prediction))

    return {
        "prediction": prediction,
        "label": list(prediction_label),
        "prob": predict_prob
    }

st.title("Iris Classification", width="stretch")
st.write("Get your Iris Species now!")

# Set Columns
left, right = st.columns(2, gap="medium", border=True)

# Sepal Input
left.subheader("Sepal Information")
sepal_length = left.number_input("Sepal Length", min_value=0.0, max_value=10.0, value=0.0)
sepal_width = left.number_input("Sepal Width", min_value=0.0, max_value=10.0, value=0.0)
# Petal Input
right.subheader("Petal Information")
petal_length = right.number_input("Petal Length", min_value=0.0, max_value=10.0, value=0.0)
petal_width = right.number_input("Petal Width", min_value=0.0, max_value=10.0, value=0.0)

# Button Predict
predict = st.button("Predict", use_container_width=True)

if predict: # Jika Button di klik maka akan menampilkan input dalam bentuk dataframe
    df = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"],
    )
    st.write(df)

    # Predict
    result = get_prediction(df, model)
    
    label = result["label"][0]
    prediction = result["prediction"][0]
    prob = result["prob"][0][prediction]
    
    st.write(f"Your Iris Species is **{prob:.0%} {label}**")