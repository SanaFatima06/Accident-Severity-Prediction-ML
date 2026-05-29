import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# ------------------------------------------------------
# CACHED LOADING (prevents constant reloading)
# ------------------------------------------------------
@st.cache_resource
def load_tree_model():
    return joblib.load("decision_tree (3).pkl")

@st.cache_resource
def load_scaler():
    return joblib.load("scaler (2).pkl")

@st.cache_resource
def load_columns():
    return joblib.load("columns (1).pkl")

@st.cache_data
def load_dataset():
    return pd.read_csv("cleaned_accidents.xls")

model = load_tree_model()
scaler = load_scaler()
saved_columns = load_columns()
data = load_dataset()

st.title("🚦 Road Accident Severity Predictor (Decision Tree Model)")

st.write("Fill the fields below to predict the severity of a road accident.")

# -------------------------------------------
# HUMAN-FRIENDLY OPTIONS (TEXT → ENCODED)
# -------------------------------------------
road_type_map = {
    "Single Carriageway": 0,
    "Dual Carriageway": 1,
    "Roundabout": 2,
    "One Way Street": 3,
    "Slip Road": 4,
    "Unknown": 5,
    "Other": 6
}

light_map = {
    "Daylight": 0,
    "Darkness - lights lit": 1,
    "Darkness - no lighting": 2,
    "Darkness - lights unknown": 3,
    "Unknown": 4
}

weather_map = {
    "Fine": 0,
    "Raining": 1,
    "Snowing": 2,
    "Fog/Mist": 3,
    "Unknown": 4
}

surface_map = {
    "Dry": 0,
    "Wet": 1,
    "Snow/Ice": 2,
    "Flood": 3
}

urban_map = {
    "Urban": 0,
    "Rural": 1
}

junction_detail_map = {
    "Not at junction": 0,
    "Roundabout": 1,
    "Mini-roundabout": 2,
    "T or staggered": 3,
    "Crossroads": 4,
    "Other junction": 5
}

junction_control_map = {
    "Uncontrolled": 0,
    "Authorised person": 1,
    "Auto Traffic Signals": 2,
    "Stop Sign": 3,
    "Give Way Sign": 4
}

# -------------------------------------------
# USER INPUT SECTION
# -------------------------------------------
st.header("🧮 Enter Accident Details Below")

Number_of_Vehicles = st.slider("Number of Vehicles", 1, 10, 1)
Number_of_Casualties = st.slider("Number of Casualties", 1, 10, 1)
Speed_limit = st.slider("Speed Limit", 20, 120, 30)
Day = st.slider("Day of Month", 1, 31, 5)
hour = st.slider("Hour of Day", 0, 23, 12)

Road_Type = st.selectbox("Road Type", road_type_map.keys())
Light_Conditions = st.selectbox("Light Conditions", light_map.keys())
Weather_Conditions = st.selectbox("Weather Conditions", weather_map.keys())
Road_Surface_Conditions = st.selectbox("Road Surface", surface_map.keys())
Urban_or_Rural_Area = st.selectbox("Urban or Rural Area", urban_map.keys())
Junction_Detail = st.selectbox("Junction Detail", junction_detail_map.keys())
Junction_Control = st.selectbox("Junction Control", junction_control_map.keys())

minutes_of_day = hour * 60

# -------------------------------------------
# BUILD INPUT DATAFRAME
# -------------------------------------------
input_data = pd.DataFrame({
    'Location_Easting_OSGR':[0],
    'Location_Northing_OSGR':[0],
    'Longitude':[0],
    'Latitude':[0],
    'Police_Force':[0],
    'Number_of_Vehicles':[Number_of_Vehicles],
    'Number_of_Casualties':[Number_of_Casualties],
    'Day_of_Week':[0],
    '1st_Road_Class':[0],
    '1st_Road_Number':[0],
    'Road_Type':[road_type_map[Road_Type]],
    'Speed_limit':[Speed_limit],
    'Junction_Detail':[junction_detail_map[Junction_Detail]],
    'Junction_Control':[junction_control_map[Junction_Control]],
    '2nd_Road_Number':[0],
    'Pedestrian_Crossing-Human_Control':[0],
    'Pedestrian_Crossing-Physical_Facilities':[0],
    'Light_Conditions':[light_map[Light_Conditions]],
    'Weather_Conditions':[weather_map[Weather_Conditions]],
    'Road_Surface_Conditions':[surface_map[Road_Surface_Conditions]],
    'Special_Conditions_at_Site':[0],
    'Carriageway_Hazards':[0],
    'Urban_or_Rural_Area':[urban_map[Urban_or_Rural_Area]],
    'Did_Police_Officer_Attend_Scene_of_Accident':[0],
    'Day':[Day],
    'Month':[0],
    'Year':[0],
    'Day_of_week':[0],
    'is_weekend':[0],
    'hour':[hour],
    'minute':[0],
    'minutes_of_day':[minutes_of_day]
})

# Ensure model columns match
for col in saved_columns:
    if col not in input_data.columns:
        input_data[col] = 0

input_data = input_data[saved_columns]

# Scale numeric columns
numeric_cols_in_model = scaler.feature_names_in_
input_data[numeric_cols_in_model] = scaler.transform(input_data[numeric_cols_in_model])

# -------------------------------------------
# DASHBOARD VISUALIZATIONS
# -------------------------------------------
with st.expander("📊 Dataset Trends Dashboard"):
    st.write("### Key Accident Trends")

    # Light conditions
    fig1, ax1 = plt.subplots()
    data.groupby('Light_Conditions')['Accident_Severity'].count().plot(kind='bar', ax=ax1)
    ax1.set_title("Accidents by Light Conditions")
    st.pyplot(fig1)

    # Weather
    fig2, ax2 = plt.subplots()
    data.groupby('Weather_Conditions')['Accident_Severity'].count().plot(kind='bar', ax=ax2)
    ax2.set_title("Accidents by Weather")
    st.pyplot(fig2)

    # Road Surface
    fig3, ax3 = plt.subplots()
    data.groupby('Road_Surface_Conditions')['Accident_Severity'].count().plot(kind='bar', ax=ax3)
    ax3.set_title("Accidents by Road Surface")
    st.pyplot(fig3)

# -------------------------------------------
# PREDICTION SECTION
# -------------------------------------------
st.header("🔍 Prediction Result")

if st.button("Predict Severity"):

    pred = model.predict(input_data)[0]

    st.subheader("Predicted Severity")
    if pred == 1:
        st.error("🚨 Fatal Accident")
    elif pred == 2:
        st.warning("⚠️ Serious Accident")
    else:
        st.success("🟢 Slight Accident")

