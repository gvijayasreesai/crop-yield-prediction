# Crop Yield Prediction - Deployment App
import streamlit as st
import pandas as pd
import pickle
import gzip

# Page Settings
st.set_page_config(page_title="Crop Yield Prediction", page_icon="🌾")
st.title("🌾 AgriMitra - Smart Crop Yield Predictor")
st.write("Enter Crop, State, Season, Area, Rainfall, Fertilizer, Pesticide - It will predict Yield as Low / Medium / High.")

# Load Model and Features
with open("feature_columns.pkl", "rb") as f:
    feature_columns=pickle.load(f)
df_train = pd.read_csv("cleaned_crop_yield.csv")
X_train = df_train[feature_columns]
y_train = pd.qcut(df_train['Yield'], 3, labels=[0,1,2]).astype(int)
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
# User Inputs
st.header("Enter Crop Details")

crop = st.selectbox("Crop", ["Rice", "Wheat", "Maize", "Sugarcane", "Cotton", "Potato", "Onion", "Soyabean", "Groundnut", "Banana"])
state = st.selectbox("State", ["Andhra Pradesh", "Telangana", "Karnataka", "Tamil Nadu", "Maharashtra", "Uttar Pradesh", "Punjab", "West Bengal", "Gujarat", "Madhya Pradesh"])
season = st.selectbox("Season", ["Kharif", "Rabi", "Summer", "Winter", "Whole Year"])
crop_year = st.number_input("Crop Year", min_value=1997, max_value=2025, value=2020)
area = st.number_input("Area (Hectares)", min_value=1.0, value=100.0)
rainfall = st.number_input("Annual Rainfall (mm)", min_value=0.0, value=800.0)
fertilizer = st.number_input("Fertilizer per ha (kg)", min_value=0.0, value=50.0)
pesticide = st.number_input("Pesticide per ha (kg)", min_value=0.0, value=10.0)

# Predict Button
if st.button("Predict Yield"):
    # Create input row with all 0
    input_data = pd.DataFrame(0, index=[0], columns=feature_columns)

    # Fill numeric values
    if 'Crop_Year' in input_data.columns:
        input_data['Crop_Year'] = crop_year
    if 'Area' in input_data.columns:
        input_data['Area'] = area
    if 'Annual_Rainfall' in input_data.columns:
        input_data['Annual_Rainfall'] = rainfall
    if 'Fertilizer_per_ha' in input_data.columns:
        input_data['Fertilizer_per_ha'] = fertilizer
    if 'Pesticide_per_ha' in input_data.columns:
        input_data['Pesticide_per_ha'] = pesticide

    # Fill One-Hot values
    for col in [f'Crop_{crop}', f'State_{state}', f'Season_{season}']:
        if col in input_data.columns:
            input_data[col] = 1

    # Prediction
    prediction = model.predict(input_data)[0]
    st.success(f"Predicted Yield Class: **{['Low','Medium','High'][int(prediction)]}**")
    # --- FARMER RECOMMENDATION - SPECIAL PART ---
    st.header("👨‍🌾 Farmer Recommendation")

    if prediction == 2:
        st.balloons()
        st.write("🌾 Excellent! High Yield expected.")
        st.write("✅ Continue with this crop. Maintain same Fertilizer and Water levels.")
    
    elif prediction == 1:
        st.write("👍 Medium Yield expected.")
        st.write("**What to do?**")
        if rainfall < 600:
            st.write("💧 Rainfall is low - Provide extra irrigation.")
        if fertilizer < 60:
            st.write("🌱 Increase Fertilizer to 60-80 kg/ha.")
        if pesticide < 15:
            st.write("🐛 Increase Pesticide slightly, pests may reduce yield.")
        st.write("👉 If you follow this, there is a high chance of getting High Yield next time.")
            if rainfall >= 600 and fertilizer >= 60 and pesticide >= 15:
                st.write("✅ All values are good! Just continue same care.")

    else: # Low
        st.write("⚠️ Low Yield expected - Be careful!")
        st.write("**What to do?**")
        if rainfall < 500:
            st.write("💧 Rainfall is very low - Don't grow this crop in this season. Try a drought-resistant crop like Groundnut / Bajra.")
        if fertilizer < 40:
            st.write("🌱 Fertilizer is very low - Do a soil test and apply fertilizer accordingly.")
        if area < 10:
            st.write("📏 Area is small - Try a high-value crop like Onion / Potato for more profit.")
        st.write(f"👉 **Suggestion:** Instead of {crop}, try a different crop for this season.")
