# 🌿 CropSense — AI Crop Recommendation System

**Voting Ensemble (Random Forest + SVC + KNN + Gradient Boosting)**  
49 crop varieties · 2200 training samples · ~88% test accuracy

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model (run once)
```bash
python train_model.py
```
This trains the Voting Ensemble and saves model artifacts to `model/`.

### 3. Run the Flask server
```bash
python app.py
```
Open **http://localhost:5000** in your browser.

---

## Project Structure

```
cropsense/
├── app.py                   # Flask backend + prediction API
├── train_model.py           # Training script (run once)
├── crop_recommendation.csv  # Dataset (2200 samples, 49 crops)
├── requirements.txt
├── model/
│   ├── voting_clf.pkl       # Trained Voting Ensemble
│   ├── scaler.pkl           # StandardScaler
│   ├── label_encoder.pkl    # LabelEncoder (49 crops)
│   └── meta.json            # Model metadata + accuracy
└── templates/
    └── index.html           # Frontend UI (dark cyberpunk theme)
```

---

## Dataset Features

| Feature     | Description               | Unit    |
|-------------|---------------------------|---------|
| N           | Nitrogen content          | kg/ha   |
| P           | Phosphorus content        | kg/ha   |
| K           | Potassium content         | kg/ha   |
| temperature | Ambient temperature       | °C      |
| humidity    | Relative humidity         | %       |
| ph          | Soil pH                   | —       |
| rainfall    | Annual rainfall           | mm/year |
| **label**   | Recommended crop (target) | —       |

---

## 49 Supported Crops

rice, maize, chickpea, kidneybeans, pigeonpeas, mothbeans, mungbean, blackgram,
lentil, pomegranate, banana, mango, grapes, watermelon, muskmelon, apple, orange,
papaya, coconut, cotton, jute, coffee, wheat, barley, sorghum, sunflower, soybean,
groundnut, sesame, mustard, tobacco, rubber, sugarcane, tea, cassava, yam, potato,
tomato, onion, garlic, ginger, turmeric, pepper, chilli, cardamom, clove,
cinnamon, vanilla, nutmeg

---

## API Endpoints

**POST `/api/predict`**
```json
{
  "N": 90, "P": 42, "K": 43,
  "temperature": 20.9,
  "humidity": 82.0,
  "ph": 6.5,
  "rainfall": 202.9
}
```
Returns: predicted crop, confidence %, top-3 recommendations, emoji, description.

**GET `/api/meta`** — Returns model metadata (accuracy, crop list, etc.)

---

## Tech Stack
- **ML**: scikit-learn VotingClassifier (RF + SVC + KNN + GradientBoosting)
- **Backend**: Python + Flask
- **Frontend**: Vanilla HTML/CSS/JS · Orbitron + Space Mono fonts · Canvas hexgrid animation
- **Data**: pandas + NumPy

---

*Built by Rahul — CropSense Portfolio Project (Nov–Dec 2024)*
