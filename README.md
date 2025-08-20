# 🏡 House Price Prediction

This project predicts house prices in **Bengaluru** using **Machine Learning**.  
It includes a trained model, Jupyter Notebook for training, and a Flask web application for serving predictions.  

---

## 🚀 Features
- Data preprocessing (handling missing values, removing outliers, encoding categorical variables)
- Trained **Linear Regression model** stored with `pickle`
- Flask app with a simple UI for predictions
- User inputs:
  - Location
  - Total Square Feet
  - Number of Bathrooms
  - BHK (size)
- Provides instant house price predictions

---

## 📂 Project Structure
House-Price-Prediction/
├── app.py # Flask web application
├── model_training.ipynb # Jupyter Notebook (model training)
├── house_price_model.pkl # Trained ML model
├── location_encoder.pkl # Encoder for location data
├── Bengaluru_House_Data.csv # Dataset
├── predict.py # Script to test predictions
├── saved_images/ # Screenshots or saved images
├── search_history.csv # Search history (if applicable)
└── requirements.txt # Dependencies
