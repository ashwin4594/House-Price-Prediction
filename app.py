import streamlit as st
from PIL import Image
import joblib
import numpy as np
import pandas as pd
import os
from datetime import datetime

# ---------- Config ----------
MODEL_FILE = "house_price_model.pkl"
ENCODER_FILE = "location_encoder.pkl"
HISTORY_FILE = "search_history.csv"
INTERESTS_FILE = "interests.csv"
IMAGES_DIR = "saved_images"
os.makedirs(IMAGES_DIR, exist_ok=True)

# ---------- Load ML objects ----------
if not os.path.exists(MODEL_FILE) or not os.path.exists(ENCODER_FILE):
    st.error("Model or encoder not found. Run model_training.py first.")
    st.stop()

model = joblib.load(MODEL_FILE)
encoder = joblib.load(ENCODER_FILE)

# ---------- Session state defaults ----------
if "last_prediction" not in st.session_state:
    st.session_state["last_prediction"] = None
if "refresh" not in st.session_state:
    st.session_state["refresh"] = 0
if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = False

# ---------- Helper functions ----------
def predict_price(location, sqft, bath, bhk, floors):
    loc_encoded = encoder.transform([[location]]).astype(float)
    numeric = np.array([[sqft, bath, bhk, floors]], dtype=float)
    input_data = np.concatenate([loc_encoded, numeric], axis=1)
    base_price = model.predict(input_data)[0]
    adjusted_price = base_price * (1 + (floors * 0.02))  # +2% per floor
    return round(adjusted_price, 2)

def extract_dominant_color(pil_img: Image.Image):
    img = pil_img.resize((50, 50))
    pixels = np.array(img).reshape(-1, 3)
    avg_color = np.mean(pixels, axis=0)
    return tuple(map(int, avg_color))

def save_image(pil_img: Image.Image):
    fname = f"img_{datetime.now().strftime('%Y%m%d_%H%M%S%f')}.png"
    path = os.path.join(IMAGES_DIR, fname)
    pil_img.save(path)
    return path

def append_to_csv(path, row: dict):
    if os.path.exists(path):
        df = pd.read_csv(path)
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(path, index=False)

def save_search(location, sqft, bath, bhk, floors, price, color, image_path=None):
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "location": location,
        "sqft": sqft,
        "bath": bath,
        "bhk": bhk,
        "floors": floors,
        "predicted_price_lakhs": price,
        "dominant_color": str(color),
        "image_path": image_path or ""
    }
    append_to_csv(HISTORY_FILE, row)

def save_interest_row(row: dict):
    append_to_csv(INTERESTS_FILE, row)

def remove_interest_at(index):
    if not os.path.exists(INTERESTS_FILE):
        return False
    df = pd.read_csv(INTERESTS_FILE)
    if index < 0 or index >= len(df):
        return False
    img_path = df.loc[index, "image_path"] if "image_path" in df.columns else ""
    df = df.drop(index).reset_index(drop=True)
    df.to_csv(INTERESTS_FILE, index=False)
    if isinstance(img_path, str) and img_path.strip() and os.path.exists(img_path):
        try:
            os.remove(img_path)
        except:
            pass
    st.session_state["refresh"] += 1
    return True

def clear_all_interests():
    if os.path.exists(INTERESTS_FILE):
        df = pd.read_csv(INTERESTS_FILE)
        if "image_path" in df.columns:
            for p in df["image_path"].dropna().unique():
                if isinstance(p, str) and p.strip() and os.path.exists(p):
                    try:
                        os.remove(p)
                    except:
                        pass
        os.remove(INTERESTS_FILE)
    st.session_state["refresh"] += 1

# ---------- CSS ----------
def get_css(dark_mode):
    if dark_mode:
        return """
        <style>
        body, .main, .block-container {
            background-color: #121212 !important;
            color: #e0e0e0 !important;
            transition: background-color 0.3s ease, color 0.3s ease;
        }
        label, .css-1aumxhk, .css-1vq4p4l, .stSelectbox>label {
            color: #e0e0e0 !important;
        }
        .stButton>button {
            background-color: #bb86fc !important;
            color: #121212 !important;
            border: none !important;
            transition: background-color 0.3s ease, color 0.3s ease;
        }
        .stButton>button:hover {
            background-color: #985eff !important;
        }
        .stTextInput>div>input, .stNumberInput>div>input, .stSelectbox>div>div>select {
            background-color: #2c2c2c !important;
            color: #e0e0e0 !important;
            border: 1px solid #444 !important;
            transition: background-color 0.3s ease, color 0.3s ease;
        }
        .stFileUploader>div>div {
            background-color: #2c2c2c !important;
            border: 1px solid #444 !important;
            color: #e0e0e0 !important;
        }
        .card {
            background-color: #1f1f1f;
            border-radius: 10px;
            padding: 15px;
            margin-bottom: 15px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.5);
            transition: transform 0.2s ease;
        }
        .card:hover {
            transform: scale(1.02);
            box-shadow: 0 6px 10px rgba(0,0,0,0.7);
        }
        </style>
        """
    else:
        return """
        <style>
        body, .main, .block-container {
            background-color: white !important;
            color: black !important;
            transition: background-color 0.3s ease, color 0.3s ease;
        }
        .card {
            background-color: #f9f9f9;
            border-radius: 10px;
            padding: 15px;
            margin-bottom: 15px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            transition: transform 0.2s ease;
        }
        .card:hover {
            transform: scale(1.02);
            box-shadow: 0 4px 8px rgba(0,0,0,0.15);
        }
        </style>
        """

# ---------- UI ----------
st.set_page_config(page_title="Bengaluru House Price Predictor", layout="wide")

# Dark mode toggle top right
dark_mode_col1, dark_mode_col2 = st.columns([9,1])
with dark_mode_col2:
    toggle = st.checkbox("🌙 Dark Mode", value=st.session_state["dark_mode"], key="dark_mode_checkbox")
    if toggle != st.session_state["dark_mode"]:
        st.session_state["dark_mode"] = toggle
        st.experimental_rerun = None  # avoid error

st.markdown(get_css(st.session_state["dark_mode"]), unsafe_allow_html=True)

st.title("🏠 Bengaluru House Price Predictor")
st.write("Upload an image, enter details, predict price and add to your Interests (like a cart).")

# Input form in one big container for full width
with st.container():
    col1, col2 = st.columns([1,1])
    with col1:
        uploaded_file = st.file_uploader("Upload house image (optional)", type=["jpg", "jpeg", "png"])
        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded House Image", use_container_width=True)
            dominant_color = extract_dominant_color(image)
            st.write(f"🎨 Dominant Color (RGB): {dominant_color}")
        else:
            image = None
            dominant_color = None
    with col2:
        locations = list(encoder.categories_[0]) if hasattr(encoder, "categories_") else []
        if not locations:
            st.error("No locations found in encoder.")
            st.stop()
        location = st.selectbox("Select Location", locations)
        sqft = st.number_input("Enter Total Sqft", min_value=300, max_value=20000, step=50, value=1000)
        bath = st.number_input("Number of Bathrooms", min_value=1, max_value=10, step=1, value=2)
        bhk = st.number_input("Number of BHK", min_value=1, max_value=10, step=1, value=2)
        floors = st.number_input("Number of Floors", min_value=1, max_value=20, step=1, value=1)

# Predict price
if st.button("🔎 Predict Price"):
    try:
        price = predict_price(location, sqft, bath, bhk, floors)
        image_path = None
        if image is not None:
            image_path = save_image(image)
        last_row = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "location": location,
            "sqft": sqft,
            "bath": bath,
            "bhk": bhk,
            "floors": floors,
            "predicted_price_lakhs": price,
            "dominant_color": str(dominant_color) if dominant_color else "",
            "image_path": image_path or ""
        }
        st.session_state["last_prediction"] = last_row
        save_search(location, sqft, bath, bhk, floors, price, dominant_color, image_path)
        st.success(f"Estimated Price: ₹{price} Lakhs")
        st.info("Calculation: base model prediction + 2% per floor adjustment.")
    except Exception as e:
        st.error(f"Prediction failed: {e}")

# Show Interest
if st.session_state.get("last_prediction") is not None:
    if st.button("💖 Show Interest in This House"):
        try:
            save_interest_row(st.session_state["last_prediction"])
            st.success("House added to your Interests!")
            st.session_state["refresh"] += 1
        except Exception as e:
            st.error(f"Failed to save interest: {e}")

st.markdown("---")

# Tabs for History and Interests
tab1, tab2 = st.tabs(["📜 Search History", "💌 My Interested Houses"])

with tab1:
    if os.path.exists(HISTORY_FILE):
        df_hist = pd.read_csv(HISTORY_FILE)
        st.dataframe(df_hist.tail(200))
    else:
        st.info("No search history yet.")

with tab2:
    if os.path.exists(INTERESTS_FILE):
        df_int = pd.read_csv(INTERESTS_FILE)
        if df_int.empty:
            st.info("No interests yet.")
        else:
            # Filters
            filter_col1, filter_col2, filter_col3, filter_col4 = st.columns(4)
            with filter_col1:
                filter_loc = st.selectbox("Filter by Location", options=["All"] + sorted(df_int['location'].dropna().unique()), key="filter_loc")
            with filter_col2:
                filter_bhk = st.selectbox("Filter by BHK", options=["All"] + sorted(df_int['bhk'].dropna().unique().astype(int).tolist()), key="filter_bhk")
            with filter_col3:
                filter_bath = st.selectbox("Filter by Bathrooms", options=["All"] + sorted(df_int['bath'].dropna().unique().astype(int).tolist()), key="filter_bath")
            with filter_col4:
                sort_option = st.selectbox("Sort by", options=["Newest First", "Oldest First", "Price: Low to High", "Price: High to Low"], key="sort_option")

            df_filtered = df_int.copy()
            if filter_loc != "All":
                df_filtered = df_filtered[df_filtered['location'] == filter_loc]
            if filter_bhk != "All":
                df_filtered = df_filtered[df_filtered['bhk'] == int(filter_bhk)]
            if filter_bath != "All":
                df_filtered = df_filtered[df_filtered['bath'] == int(filter_bath)]

            if sort_option == "Newest First":
                df_filtered = df_filtered.sort_values("timestamp", ascending=False)
            elif sort_option == "Oldest First":
                df_filtered = df_filtered.sort_values("timestamp", ascending=True)
            elif sort_option == "Price: Low to High":
                df_filtered = df_filtered.sort_values("predicted_price_lakhs", ascending=True)
            elif sort_option == "Price: High to Low":
                df_filtered = df_filtered.sort_values("predicted_price_lakhs", ascending=False)

            for idx, row in df_filtered.iterrows():
                with st.container():
                    st.markdown(f"""
                        <div class="card">
                            <div style="display:flex; gap:15px; align-items:center;">
                                <div style="flex-shrink:0;">
                    """, unsafe_allow_html=True)
                    img_path = row.get("image_path", "")
                    if isinstance(img_path, str) and img_path and os.path.exists(img_path):
                        st.image(img_path, width=150, use_column_width=False)
                    else:
                        st.write("No image")

                    st.markdown(f"""
                                </div>
                                <div>
                                    <h4 style="margin:0;">Location: {row.get('location', '')}</h4>
                                    <p style="margin:0;">Sqft: {row.get('sqft', '')}</p>
                                    <p style="margin:0;">BHK: {row.get('bhk', '')} | Bath: {row.get('bath', '')} | Floors: {row.get('floors', '')}</p>
                                    <p style="margin:0; font-weight:bold;">Price: ₹{row.get('predicted_price_lakhs', '')} Lakhs</p>
                                </div>
                                <div style="margin-left:auto;">
                    """, unsafe_allow_html=True)

                    remove_key = f"remove_{idx}_{st.session_state['refresh']}"
                    if st.button("❌ Remove", key=remove_key):
                        removed = remove_interest_at(idx)
                        if removed:
                            st.warning("Removed from interests. Please click the Refresh button below to update the list.")
                    st.markdown("</div></div></div>", unsafe_allow_html=True)
            
            # Refresh button for Interests list
            if st.button("🔄 Refresh Interests List"):
                st.session_state["refresh"] += 1
                st.experimental_rerun = None  # to avoid error - no rerun call

    else:
        st.info("No interests yet.")

# Clear all interests button below interests tab
if os.path.exists(INTERESTS_FILE):
    if st.button("🗑️ Clear All Interests"):
        clear_all_interests()
        st.warning("All interests cleared. Please click the Refresh button above to update.")
