# predict.py
import joblib
import numpy as np

# Load trained model
model = joblib.load("house_price_model.pkl")

def predict_price(location, sqft, bath, bhk):
    """
    Predicts the price of a house given features.
    """
    data = np.array([[location, sqft, bath, bhk]])
    prediction = model.predict(data)[0]
    return round(prediction, 2)

if __name__ == "__main__":
    # Example usage
    loc = "Whitefield"
    sqft = 1200
    bath = 2
    bhk = 3

    price = predict_price(loc, sqft, bath, bhk)
    print(f"Predicted Price for {bhk} BHK in {loc} ({sqft} sqft, {bath} baths): ₹{price} Lakhs")
