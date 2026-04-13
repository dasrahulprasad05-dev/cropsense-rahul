"""
CropSense — Flask API Backend
Run: python app.py
"""
import os, json, pickle, traceback
import numpy as np
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)
MODEL_DIR = "model"

# ── Load artefacts at startup ─────────────────────────────────────────────────
def load_model():
    with open(f"{MODEL_DIR}/voting_clf.pkl",    "rb") as f: clf    = pickle.load(f)
    with open(f"{MODEL_DIR}/scaler.pkl",        "rb") as f: scaler = pickle.load(f)
    with open(f"{MODEL_DIR}/label_encoder.pkl", "rb") as f: le     = pickle.load(f)
    with open(f"{MODEL_DIR}/meta.json")               as f: meta   = json.load(f)
    return clf, scaler, le, meta

clf, scaler, le, meta = load_model()

# ── Crop info (emoji + description) ──────────────────────────────────────────
CROP_INFO = {
    "rice":        {"emoji":"🌾","desc":"Staple cereal; thrives in flooded paddies with warm, humid conditions."},
    "maize":       {"emoji":"🌽","desc":"Versatile cereal grain; needs well-drained soil and moderate rainfall."},
    "chickpea":    {"emoji":"🫘","desc":"Protein-rich legume; prefers cool, dry weather and loamy soil."},
    "kidneybeans": {"emoji":"🫘","desc":"Nutritious legume; grows best in temperate climates with consistent moisture."},
    "pigeonpeas":  {"emoji":"🫘","desc":"Drought-tolerant legume; adapts to tropical and semi-arid regions."},
    "mothbeans":   {"emoji":"🫘","desc":"Hardy legume; excels in hot, arid soils with minimal irrigation."},
    "mungbean":    {"emoji":"🫘","desc":"Fast-growing legume; prefers warm weather and fertile, well-drained soil."},
    "blackgram":   {"emoji":"🫘","desc":"Nitrogen-fixing legume; thrives in humid tropical climates."},
    "lentil":      {"emoji":"🫘","desc":"Cold-hardy legume; needs cool temperatures and low to moderate rainfall."},
    "pomegranate": {"emoji":"🍎","desc":"Drought-tolerant fruit; prefers hot, dry summers and mild winters."},
    "banana":      {"emoji":"🍌","desc":"Tropical fruit; thrives in hot, humid conditions with deep, fertile soil."},
    "mango":       {"emoji":"🥭","desc":"Tropical fruit; requires hot summers, dry winters, and sandy loam soil."},
    "grapes":      {"emoji":"🍇","desc":"Vine fruit; best in well-drained soil with cool winters and warm summers."},
    "watermelon":  {"emoji":"🍉","desc":"Summer fruit; needs sandy soil, full sun, and warm temperatures."},
    "muskmelon":   {"emoji":"🍈","desc":"Sweet melon; thrives in light, sandy loam with high temperatures."},
    "apple":       {"emoji":"🍎","desc":"Temperate fruit; needs cold winters for dormancy and well-drained loam."},
    "orange":      {"emoji":"🍊","desc":"Citrus fruit; prefers subtropical climates with mild winters and sandy loam."},
    "papaya":      {"emoji":"🧡","desc":"Tropical fruit; grows quickly in warm, humid environments with rich soil."},
    "coconut":     {"emoji":"🥥","desc":"Palm fruit; needs tropical climate, sandy soil, and high humidity."},
    "cotton":      {"emoji":"🌿","desc":"Cash crop fiber; requires long, hot growing seasons and well-drained soil."},
    "jute":        {"emoji":"🌿","desc":"Bast fiber crop; thrives in warm, wet tropical climates."},
    "coffee":      {"emoji":"☕","desc":"Beverage crop; grows in tropical highlands with consistent rainfall."},
    "wheat":       {"emoji":"🌾","desc":"Staple cereal; prefers cool, dry weather and well-drained loam."},
    "barley":      {"emoji":"🌾","desc":"Cereal grain; cold-tolerant, grows in poor soils with low rainfall."},
    "sorghum":     {"emoji":"🌾","desc":"Drought-resistant cereal; ideal for hot, dry regions."},
    "sunflower":   {"emoji":"🌻","desc":"Oilseed crop; grows in well-drained soil with full sun exposure."},
    "soybean":     {"emoji":"🫘","desc":"Protein-rich oilseed; prefers warm climates and well-drained fertile soil."},
    "groundnut":   {"emoji":"🥜","desc":"Oilseed legume; needs sandy loam, warm temperatures, and moderate rain."},
    "sesame":      {"emoji":"🌿","desc":"Oilseed crop; tolerates drought and grows in well-drained sandy soils."},
    "mustard":     {"emoji":"🌿","desc":"Oilseed crop; thrives in cool weather and loamy, well-drained soil."},
    "tobacco":     {"emoji":"🌿","desc":"Cash crop; prefers light sandy loam, warm temperatures, and low rainfall."},
    "rubber":      {"emoji":"🌳","desc":"Latex tree; thrives in hot, humid tropical regions with high rainfall."},
    "sugarcane":   {"emoji":"🎋","desc":"Sugar crop; needs hot, wet climate and deep, well-drained fertile soil."},
    "tea":         {"emoji":"🍵","desc":"Beverage crop; grows in acidic soil in tropical/subtropical highlands."},
    "cassava":     {"emoji":"🥔","desc":"Root crop; drought-tolerant, thrives in tropical soils low in nutrients."},
    "yam":         {"emoji":"🍠","desc":"Root crop; prefers warm, humid tropics with deep, loose, fertile soil."},
    "potato":      {"emoji":"🥔","desc":"Starchy tuber; grows best in cool climates with rich, well-drained soil."},
    "tomato":      {"emoji":"🍅","desc":"Versatile fruit; needs warm weather, fertile soil, and regular watering."},
    "onion":       {"emoji":"🧅","desc":"Bulb vegetable; prefers cool climates, well-drained sandy loam."},
    "garlic":      {"emoji":"🧄","desc":"Bulb crop; grows in well-drained soil with cool winters."},
    "ginger":      {"emoji":"🫚","desc":"Rhizome spice; thrives in hot, humid tropics with rich, loamy soil."},
    "turmeric":    {"emoji":"🟡","desc":"Spice rhizome; needs hot, humid climate and well-drained loamy soil."},
    "pepper":      {"emoji":"🌶️","desc":"Spice vine; requires tropical climate, high humidity, and rich soil."},
    "chilli":      {"emoji":"🌶️","desc":"Hot spice; grows in warm, dry conditions with fertile, well-drained soil."},
    "cardamom":    {"emoji":"🌿","desc":"Aromatic spice; thrives in tropical forests with shade and high humidity."},
    "clove":       {"emoji":"🌿","desc":"Spice tree; needs tropical climate, rich volcanic soil, and high rainfall."},
    "cinnamon":    {"emoji":"🌿","desc":"Spice bark; thrives in tropical regions with sandy soil and heavy rainfall."},
    "vanilla":     {"emoji":"🌿","desc":"Orchid vine spice; needs tropical humidity, shade, and well-drained soil."},
    "nutmeg":      {"emoji":"🌿","desc":"Spice seed; grows in humid tropical climate with fertile, well-drained soil."},
}

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html", meta=meta)

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        features = [
            float(data["N"]),
            float(data["P"]),
            float(data["K"]),
            float(data["temperature"]),
            float(data["humidity"]),
            float(data["ph"]),
            float(data["rainfall"]),
        ]
        X_in   = np.array(features).reshape(1, -1)
        X_sc   = scaler.transform(X_in)
        pred   = clf.predict(X_sc)[0]
        proba  = clf.predict_proba(X_sc)[0]

        # top-3 predictions
        top3_idx = np.argsort(proba)[::-1][:3]
        top3 = [
            {"crop": le.classes_[i], "confidence": round(float(proba[i]) * 100, 2)}
            for i in top3_idx
        ]
        crop_name = le.classes_[pred]
        info      = CROP_INFO.get(crop_name, {"emoji":"🌱","desc":"A great crop for your conditions."})

        return jsonify({
            "success":    True,
            "prediction": crop_name,
            "emoji":      info["emoji"],
            "description":info["desc"],
            "confidence": round(float(proba[pred]) * 100, 2),
            "top3":       top3,
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e), "trace": traceback.format_exc()}), 500

@app.route("/api/meta", methods=["GET"])
def api_meta():
    return jsonify(meta)

if __name__ == "__main__":
    print("🌿 CropSense starting on http://localhost:5000")
    app.run(debug=True, port=5000)
