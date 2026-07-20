import streamlit as st
import pandas as pd
import joblib


st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# Load Model
model = joblib.load("KNN_heart.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

st.markdown("""
<style>

.main{
    background-color:#F8FAFC;
}

.title{
    font-size:40px;
    font-weight:bold;
    color:#C62828;
}

.subtitle{
    font-size:18px;
    color:#555;
}

.stButton>button{
    width:100%;
    background:#D32F2F;
    color:white;
    height:50px;
    border-radius:10px;
    font-size:18px;
}

.stButton>button:hover{
    background:#B71C1C;
    color:white;
}

.result{
    padding:20px;
    border-radius:12px;
    font-size:22px;
    text-align:center;
}

</style>
""", unsafe_allow_html=True)



st.markdown("<p class='title'>❤️ Heart Disease Prediction System</p>", unsafe_allow_html=True)

st.markdown("<p class='subtitle'>Predict the likelihood of heart disease using a trained KNN Machine Learning model.</p>", unsafe_allow_html=True)

st.divider()


left, right = st.columns([2,1])

with left:

    st.subheader("Patient Information")

    age = st.slider("Age",18,100,45)

    restingbp = st.number_input(
        "Resting Blood Pressure (mm Hg)",
        50,
        250,
        120
    )

    cholesterol = st.number_input(
        "Cholesterol",
        0,
        700,
        200
    )

    fasting = st.selectbox(
        "Fasting Blood Sugar >120 mg/dl",
        ["No","Yes"]
    )

    maxhr = st.slider(
        "Maximum Heart Rate",
        60,
        220,
        150
    )

    oldpeak = st.slider(
        "Oldpeak",
        0.0,
        7.0,
        1.0,
        0.1
    )

with right:

    st.subheader("Clinical Details")

    sex = st.radio(
        "Gender",
        ["Male","Female"]
    )

    chest = st.selectbox(
        "Chest Pain Type",
        [
            "ASY",
            "ATA",
            "NAP",
            "TA"
        ]
    )

    ecg = st.selectbox(
        "Resting ECG",
        [
            "LVH",
            "Normal",
            "ST"
        ]
    )

    angina = st.selectbox(
        "Exercise Induced Angina",
        [
            "No",
            "Yes"
        ]
    )

    slope = st.selectbox(
        "ST Slope",
        [
            "Down",
            "Flat",
            "Up"
        ]
    )

st.divider()

# ---------------------------------------------------
# Prediction
# ---------------------------------------------------

if st.button("Predict Heart Disease"):

    input_data = pd.DataFrame(
        0,
        index=[0],
        columns=columns
    )

    input_data["Age"] = age
    input_data["RestingBP"] = restingbp
    input_data["Cholesterol"] = cholesterol
    input_data["FastingBS"] = 1 if fasting=="Yes" else 0
    input_data["MaxHR"] = maxhr
    input_data["Oldpeak"] = oldpeak

    if sex=="Male":
        input_data["Sex_M"]=1

    if chest=="ATA":
        input_data["ChestPainType_ATA"]=1
    elif chest=="NAP":
        input_data["ChestPainType_NAP"]=1
    elif chest=="TA":
        input_data["ChestPainType_TA"]=1

    if ecg=="Normal":
        input_data["RestingECG_Normal"]=1
    elif ecg=="ST":
        input_data["RestingECG_ST"]=1

    if angina=="Yes":
        input_data["ExerciseAngina_Y"]=1

    if slope=="Flat":
        input_data["ST_Slope_Flat"]=1
    elif slope=="Up":
        input_data["ST_Slope_Up"]=1

    scaled = scaler.transform(input_data)

    prediction = model.predict(scaled)[0]

    probability = model.predict_proba(scaled)[0]

    confidence = max(probability)*100

    st.divider()

    if prediction==1:

        st.error(
            f"⚠️ High Risk of Heart Disease\n\nConfidence : {confidence:.2f}%"
        )

    else:

        st.success(
            f"✅ Low Risk of Heart Disease\n\nConfidence : {confidence:.2f}%"
        )

    st.subheader("Prediction Probabilities")

    st.progress(float(confidence)/100)

    st.write(
        pd.DataFrame({
            "Class":["No Disease","Heart Disease"],
            "Probability":probability
        })
    )

st.divider()

st.caption(
    "This application is intended for educational purposes only and should not replace professional medical advice."
)