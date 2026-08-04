import joblib
from flask import Flask, jsonify, render_template, request
import numpy as np
import pandas as pd
import traceback

app = Flask(__name__)

# تحميل النموذج المحفوظ
MODEL_PATH = "house_price_model.pkl"
try:
  model = joblib.load(MODEL_PATH)
  print("تم تحميل النموذج بنجاح!")
except Exception as e:
  model = None
  print(f"خطأ في تحميل النموذج: {e}")


@app.route("/")
def home():
  return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
  if model is None:
    return jsonify({"error": "النموذج غير محمل."})

  try:
    req_data = request.json

    # تجهيز المدخلات مع إضافة القيم الافتراضية للأعمدة التي يطلبها النموذج
    input_data = {
        "location": req_data.get("location", "thane"),
        "Carpet Area": req_data.get("Carpet Area", "500 sqft"),
        "Status": req_data.get("Status", "Ready to Move"),
        "Bathroom": str(req_data.get("Bathroom", "1")),
        "Balcony": str(req_data.get("Balcony", "1")),
        "Furnishing": req_data.get("Furnishing", "Unfurnished"),
        # الأعمدة الإضافية التي يتطلبها النموذج لكي لا يحدث خطأ
        "facing": "North",
        "Society": "unknown",
        "Ownership": "Freehold",
        "total_floors": "1",
        "overlooking": "others",
        "Transaction": "Resale",
        "current_floor": "1",
        "edit_area": "500",
    }

    input_df = pd.DataFrame([input_data])

    # التنبؤ
    prediction = model.predict(input_df)[0]

    print("Prediction =", prediction)

    predicted_price = prediction

    return jsonify(
        {"success": True, "predicted_price_rupees": round(float(predicted_price), 2)}
    )
  
  except Exception as e:
    traceback.print_exc()
    return jsonify({"error": str(e)}), 500
  


if __name__ == "__main__":
  app.run(debug=True)