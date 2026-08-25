# CrimeSense CDT — Chennai Crime Intelligence Platform

CrimeSense is a complete Cognitive Digital Twin (CDT) that offers predictive crime analytics and law enforcement deployment recommendations using machine learning (Ensemble, Stacking, K-Means, Gradient Boosting). It features a robust Python/Flask backend and an intuitive frontend dashboard built with Bootstrap 5 and Chart.js.

## Modules

1. **Synthetic Dataset Generation (`generate_dataset.py`)**
   - Implements realistic parameters mapped to real Chennai coordinates across all zones.
   - Generates 1,000+ realistic crime data points over the last 5 years factoring in time of day, weather, festival days, unemployment index, and more.

2. **ML Pipeline (`train_models.py`)**
   - **Model 1 (Crime Prediction):** A Stacking Classifier using Random Forest, XGBoost, LightGBM, and Logistic Regression to predict exact crime types.
   - **Model 2 (Deployment Recommender):** A Gradient Boosting Regressor pipeline to estimate the number of police units to deploy based on context and severity.
   - **Hotspot Clustering:** K-Means on geo-coordinates to establish live activity clusters.

3. **Full-Stack Application (`app.py`)**
   - Flask API housing the ML inference engine.
   - Live dashboard visualizer for generated CSV trends.
   - Integration with Folium GIS to provide dynamic map components embedded into Jinja2 templates.

## Setup & Installation

### 1. Install Requirements
```bash
pip install -r requirements.txt
```

### 2. Generate Data
```bash
python generate_dataset.py
```

### 3. Train Models
Train the ensemble model structure. It will save the serialized pipelines into the `/models/` directory.
```bash
python train_models.py
```

### 4. Run Application Server
Start the Flask web app locally.
```bash
python app.py
```

### 5. Access
Open your browser and navigate to `http://127.0.0.1:5000/`.
- **Username:** `admin`
- **Password:** `admin`

## Hosting
- Local: `d:/crime/.venv/Scripts/python.exe app.py`
- WSGI / production host: `gunicorn wsgi:app --bind 0.0.0.0:5000`
- Heroku-like deployment uses `Procfile`

## Technologies Used
- **Backend:** Python, Flask, Flask-Login, Joblib
- **Machine Learning:** Scikit-Learn, LightGBM, XGBoost, Pandas, NumPy
- **Frontend / GIS:** HTML5/CSS3, Bootstrap 5, Chart.js, Folium, Leaflet
