import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# -----------------------------
# Load model + encoder
# -----------------------------
model = joblib.load("decision_tree_demo.pkl")
target_le = joblib.load("label_encoder_demo.pkl")   # DO NOT REMOVE THIS

# -----------------------------
# Mappings for dropdowns
# -----------------------------
light_conditions_map = {
    0: "Daylight",
    1: "Darkness - lights lit",
    2: "Darkness - lights unlit",
    3: "Darkness - no lighting"
}

weather_conditions_map = {
    0: "Fine no high winds",
    1: "Raining no high winds",
    2: "Snowing no high winds",
    3: "Fog or mist",
    4: "Other",
    5: "Unknown"
}

road_surface_map = {
    0: "Dry",
    1: "Wet or damp",
    2: "Snow",
    3: "Frost or ice",
    4: "Flood over 3cm",
    5: "Other",
    6: "Unknown"
}

urban_rural_map = {
    0: "Urban",
    1: "Rural"
}

police_attend_map = {
    0: "Yes",
    1: "No",
    2: "Unknown"
}

# -----------------------------
# UI
# -----------------------------
st.title("🚦Road Accident Severity Prediction and Visualizations")
st.write("Prediction + Visualizaions")

# Numeric inputs
police_force = st.number_input("Police Force Code", 1, 50, 1)
num_vehicles = st.number_input("Number of Vehicles", 1, 10, 2)
num_casualties = st.number_input("Number of Casualties", 1, 10, 1)

# Dropdowns
light = st.selectbox("Light Conditions", list(light_conditions_map.values()))
weather = st.selectbox("Weather Conditions", list(weather_conditions_map.values()))
road = st.selectbox("Road Surface Conditions", list(road_surface_map.values()))
urban = st.selectbox("Urban or Rural Area", list(urban_rural_map.values()))
police_attend = st.selectbox("Did Police Officer Attend Scene?", list(police_attend_map.values()))

# Convert labels → numeric codes
light_code = [k for k,v in light_conditions_map.items() if v == light][0]
weather_code = [k for k,v in weather_conditions_map.items() if v == weather][0]
road_code = [k for k,v in road_surface_map.items() if v == road][0]
urban_code = [k for k,v in urban_rural_map.items() if v == urban][0]
attend_code = [k for k,v in police_attend_map.items() if v == police_attend][0]

# Prepare dataframe
input_df = pd.DataFrame({
    "Police_Force": [police_force],
    "Number_of_Vehicles": [num_vehicles],
    "Number_of_Casualties": [num_casualties],
    "Light_Conditions": [light_code],
    "Weather_Conditions": [weather_code],
    "Road_Surface_Conditions": [road_code],
    "Urban_or_Rural_Area": [urban_code],
    "Did_Police_Officer_Attend_Scene_of_Accident": [attend_code]
})



# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict Accident Severity"):
    pred_encoded = model.predict(input_df)[0]
    pred_label = target_le.inverse_transform([pred_encoded])[0]

    st.success(f"Predicted Accident Severity: **{pred_label}**")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

st.subheader("Feature-Based Severity Demo Charts")

# -----------------------------
# Demo counts for Light Conditions
# -----------------------------
light_conditions_demo = ["Daylight", "Darkness - lights lit", "Darkness - lights unlit", "Darkness - no lighting"]
# Random demo severity counts for each light condition
severity_demo_counts = {
    "Daylight": [50, 30, 120],      # [Fatal, Serious, Slight]
    "Darkness - lights lit": [20, 25, 80],
    "Darkness - lights unlit": [10, 15, 50],
    "Darkness - no lighting": [5, 10, 25]
}

# Convert to DataFrame for plotting
df_demo = pd.DataFrame(severity_demo_counts, index=["Fatal", "Serious", "Slight"]).T

# Plot
fig, ax = plt.subplots(figsize=(8,5))
df_demo.plot(kind="bar", stacked=True, color=["red","orange","green"], ax=ax)
ax.set_ylabel("Number of Accidents (Demo)")
ax.set_xlabel("Light Conditions")
ax.set_title("Accident Severity vs Light Conditions (Demo)")
ax.legend(title="Severity")
st.pyplot(fig)

# -----------------------------
# Similarly, you can do Weather Conditions
# -----------------------------
weather_demo = ["Fine no high winds", "Raining", "Snowing", "Fog or mist", "Other", "Unknown"]
severity_weather_counts = {
    "Fine no high winds": [40, 35, 150],
    "Raining": [15, 20, 60],
    "Snowing": [5, 10, 20],
    "Fog or mist": [10, 12, 25],
    "Other": [3, 5, 15],
    "Unknown": [2, 3, 10]
}

df_weather = pd.DataFrame(severity_weather_counts, index=["Fatal", "Serious", "Slight"]).T

fig2, ax2 = plt.subplots(figsize=(8,5))
df_weather.plot(kind="bar", stacked=True, color=["red","orange","green"], ax=ax2)
ax2.set_ylabel("Number of Accidents (Demo)")
ax2.set_xlabel("Weather Conditions")
ax2.set_title("Accident Severity vs Weather Conditions (Demo)")
ax2.legend(title="Severity")
st.pyplot(fig2)



    # --------------------------
    # Simple Bar Graph
    # --------------------------
severity_counts = pd.Series([pred_encoded]).value_counts()

    # Make bar chart
fig, ax = plt.subplots()
ax.bar(target_le.classes_, [1 if cls == pred_label else 0 for cls in target_le.classes_])
ax.set_xlabel("Severity")
ax.set_ylabel("Count")
ax.set_title("Predicted Severity Count")

st.pyplot(fig)


