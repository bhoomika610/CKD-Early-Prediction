from flask import Flask, render_template, request
import numpy as np
import joblib
from tensorflow.keras.models import load_model   # ✅ Correct import
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

# -----------------------------
# Load models
# -----------------------------
try:
    ann_model = load_model("ckd_ann.h5")   # ANN (Keras model)
    print("✅ ANN model loaded successfully")
except:
    ann_model = None
    print("⚠️ ANN model not found, skipping...")

try:
    rf_model = joblib.load("CKD.pkl")       # Random Forest (Pickle model)
    print("✅ Random Forest model loaded successfully")
except:
    rf_model = None
    print("⚠️ Random Forest model not found, skipping...")

# If you used a scaler during training, load it
try:
    scaler = joblib.load("scaler.pkl")
    print("✅ Scaler loaded successfully")
except:
    scaler = None
    print("⚠️ Scaler not found, predictions may be incorrect without scaling.")

# -----------------------------
# Home Page
# -----------------------------
@app.route('/')
def home():
    return render_template('index.html')

# -----------------------------
# Prediction Route
# -----------------------------
@app.route('/predict', methods=['POST'])
def predict():
    try:
        form_data = request.form.to_dict()
        print("Form Data:", form_data)  # Debugging
        model_choice = form_data.pop("model_choice", "ann")

        # Convert features to float
        features = [float(x) for x in form_data.values()]
        features = np.array(features).reshape(1, -1)

        if scaler:
            features = scaler.transform(features)

        print("Model Choice Selected:", model_choice)

        if model_choice == "ann" and ann_model is not None:
            prediction = ann_model.predict(features)
            prediction = (prediction > 0.5).astype(int)[0][0]
        elif model_choice == "rf" and rf_model is not None:
            prediction = rf_model.predict(features)[0]
        else:
            return render_template("index.html", prediction_text="⚠️ No valid model available!")

        result = "⚠️ High chance of CKD!" if prediction == 1 else "✅ Low chance of CKD!"
        return render_template("index.html", prediction_text=result)

    except Exception as e:
        return f"Error in prediction: {str(e)}"


# -----------------------------
# Run Flask
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)

