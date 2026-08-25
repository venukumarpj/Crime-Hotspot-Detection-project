from flask import Flask, render_template, request, redirect, url_for, flash, session
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
import pandas as pd
import numpy as np
import joblib
import folium
from folium.plugins import HeatMap, MarkerCluster
import os
from datetime import datetime

app = Flask(__name__)
app.config['SECRET_KEY'] = 'super-secret-crime-sense-key'

# Setup Flask-Login
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

class User(UserMixin):
    def __init__(self, id):
        self.id = id

@login_manager.user_loader
def load_user(user_id):
    if user_id == 'admin':
        return User(user_id)
    return None

# Load Models
models_dir = os.path.join(os.path.dirname(__file__), 'models')
try:
    crime_predictor = joblib.load(os.path.join(models_dir, 'crime_predictor.pkl'))
    deployment_recommender = joblib.load(os.path.join(models_dir, 'deployment_recommender.pkl'))
    kmeans_hotspots = joblib.load(os.path.join(models_dir, 'kmeans_hotspots.pkl'))
    label_encoders = joblib.load(os.path.join(models_dir, 'label_encoders.pkl'))
    target_encoder = joblib.load(os.path.join(models_dir, 'target_encoder.pkl'))
    scaler = joblib.load(os.path.join(models_dir, 'scaler.pkl'))
    df = pd.read_csv('chennai_crime_data.csv')
except Exception as e:
    print(f"Error loading models or data: {e}. Ensure you have run generate_dataset.py and train_models.py.")
    
# Chennai center for map
CHENNAI_COORDS = [13.0827, 80.2707]

@app.route('/')
def index():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        if username == 'admin' and password == 'admin':
            user = User(username)
            login_user(user)
            return redirect(url_for('dashboard'))
        flash('Invalid credentials. Use admin / admin')
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    # Analytics data for Chart.js
    hourly_counts = df['hour'].value_counts().sort_index().tolist()
    crime_types = df['crime_type'].value_counts().index.tolist()
    crime_type_counts = df['crime_type'].value_counts().tolist()
    top_zones = df['zone'].value_counts().index.tolist()
    zone_counts = df['zone'].value_counts().tolist()

    severity_series = df['crime_severity'].value_counts().sort_index()
    severity_labels = [str(v) for v in severity_series.index.tolist()]
    severity_counts = severity_series.tolist()

    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    day_series = df['day_of_week'].value_counts().reindex(day_order, fill_value=0)
    day_labels = day_series.index.tolist()
    day_counts = day_series.tolist()

    weather_series = df['weather'].value_counts()
    weather_labels = weather_series.index.tolist()
    weather_counts = weather_series.tolist()

    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    monthly_series = df['month'].value_counts().reindex(range(1, 13), fill_value=0).sort_index()
    monthly_labels = [month_names[m - 1] for m in monthly_series.index.tolist()]
    monthly_counts = monthly_series.tolist()

    district_series = df.groupby('district').size().sort_values(ascending=False).head(8)
    district_labels = district_series.index.tolist()
    district_counts = district_series.tolist()

    activity_series = df['is_night'].replace({0: 'Daytime', 1: 'Nighttime'}).value_counts()
    activity_labels = activity_series.index.tolist()
    activity_counts = activity_series.tolist()

    summary_stats = {
        'total_incidents': int(len(df)),
        'high_severity_incidents': int((df['crime_severity'] >= 8).sum()),
        'peak_hour': int(df['hour'].value_counts().idxmax()),
        'top_zone': df['zone'].value_counts().index[0],
        'dominant_weather': df['weather'].value_counts().index[0]
    }
    
    # Top 10 hotspots
    hotspots_table = df.groupby('district').size().reset_index(name='count').sort_values('count', ascending=False).head(10).to_dict('records')
    
    return render_template('dashboard.html', 
                         hourly_counts=hourly_counts,
                         crime_types=crime_types,
                         crime_type_counts=crime_type_counts,
                         top_zones=top_zones,
                         zone_counts=zone_counts,
                         hotspots_table=hotspots_table,
                         summary_stats=summary_stats,
                         severity_labels=severity_labels,
                         severity_counts=severity_counts,
                         day_labels=day_labels,
                         day_counts=day_counts,
                         weather_labels=weather_labels,
                         weather_counts=weather_counts,
                         monthly_labels=monthly_labels,
                         monthly_counts=monthly_counts,
                         district_labels=district_labels,
                         district_counts=district_counts,
                         activity_labels=activity_labels,
                         activity_counts=activity_counts)

@app.route('/predictor', methods=['GET', 'POST'])
@login_required
def predictor():
    now = datetime.now()
    current_hour = now.hour
    current_day = now.strftime('%A')
    
    if request.method == 'POST':
        # Get form data
        zone = request.form.get('zone')
        weather = request.form.get('weather')
        hour = int(request.form.get('hour'))
        day = request.form.get('day_of_week')
        is_night = 1 if (hour >= 19 or hour <= 5) else 0
        is_weekend = 1 if day in ['Saturday', 'Sunday'] else 0
        month = now.month
        is_festival_day = 0 # Mock for simplify
        
        if zone == 'All':
            districts = df['district'].unique().tolist()
        else:
            districts = df[df['zone'] == zone]['district'].unique().tolist()
            
        results = []
        
        try:
            for district in districts:
                current_zone = df[df['district'] == district]['zone'].iloc[0] if zone == 'All' else zone
                
                input_data = pd.DataFrame({
                    'hour': [hour],
                    'day_of_week': [day],
                    'month': [month],
                    'zone': [current_zone],
                    'district': [district],
                    'weather': [weather],
                    'is_festival_day': [is_festival_day],
                    'is_weekend': [is_weekend],
                    'is_night': [is_night],
                    'population_density': ['High'],
                    'street_lighting': ['Moderate'],
                    'alcohol_outlet_nearby': [1]
                })
                
                for col in label_encoders:
                    if input_data[col][0] in label_encoders[col].classes_:
                        input_data[col] = label_encoders[col].transform(input_data[col])
                    else:
                        input_data[col] = 0
                
                scaled_input = scaler.transform(input_data)
                
                pred_crime_encoded = crime_predictor.predict(scaled_input)[0]
                pred_crime_probs = crime_predictor.predict_proba(scaled_input)[0]
                pred_crime = target_encoder.inverse_transform([pred_crime_encoded])[0]
                crime_score = int(max(pred_crime_probs) * 100)
                
                if crime_score >= 80:
                    risk_level = "CRITICAL"
                    badge = "danger"
                elif crime_score >= 60:
                    risk_level = "HIGH"
                    badge = "warning"
                elif crime_score >= 40:
                    risk_level = "MEDIUM"
                    badge = "info"
                else:
                    risk_level = "LOW"
                    badge = "success"
                    
                deploy_units = int(round(max(1, deployment_recommender.predict(scaled_input)[0])))
                
                results.append({
                    'district': district,
                    'pred_crime': pred_crime,
                    'crime_score': crime_score,
                    'risk_level': risk_level,
                    'badge': badge,
                    'deploy_units': deploy_units
                })
                
            results = sorted(results, key=lambda x: x['crime_score'], reverse=True)
            return render_template('predictor.html', result=True, results=results, zone=zone, current_hour=current_hour, current_day=current_day)
        except Exception as e:
            flash(f"Error making prediction. {e}")
            return render_template('predictor.html', current_hour=current_hour, current_day=current_day)
            
    return render_template('predictor.html', current_hour=current_hour, current_day=current_day)

@app.route('/map')
@login_required
def gis_map():
    # Create Folium map
    m = folium.Map(location=CHENNAI_COORDS, zoom_start=11, tiles="CartoDB positron")
    
    # Add Heatmap
    heat_data = [[row['latitude'], row['longitude']] for index, row in df.iterrows()]
    HeatMap(heat_data, radius=15, gradient={0.2: 'blue', 0.4: 'lime', 0.6: 'orange', 1: 'red'}).add_to(m)
    
    # Add cluster markers
    marker_cluster = MarkerCluster().add_to(m)
    # Just show a sample to avoid overloading the UI
    sample_df = df.sample(min(200, len(df)))
    for idx, row in sample_df.iterrows():
        folium.CircleMarker(
            location=[row['latitude'], row['longitude']],
            radius=5,
            popup=f"{row['crime_type']} at {row['time']}",
            color='red',
            fill=True,
            fill_color='red'
        ).add_to(marker_cluster)
        
    m.save('templates/folium_map.html')
    return render_template('map.html')

@app.route('/map_iframe')
@login_required
def map_iframe():
    return render_template('folium_map.html')

@app.route('/incidents')
@login_required
def incidents():
    return render_template('incidents.html')

@app.route('/records')
@login_required
def records():
    return render_template('records.html')

@app.route('/patrols')
@login_required
def patrols():
    patrol_zones = [
        {"zone": "North Chennai", "priority": "High", "units": 12, "coverage": 84, "focus": "Night Market Patrols"},
        {"zone": "Central Chennai", "priority": "Critical", "units": 16, "coverage": 91, "focus": "Transit Hub Monitoring"},
        {"zone": "West Chennai", "priority": "Medium", "units": 9, "coverage": 71, "focus": "Residential Safety Checks"},
        {"zone": "South Chennai", "priority": "High", "units": 11, "coverage": 79, "focus": "Beachfront and Marina Watch"},
        {"zone": "East Chennai", "priority": "Medium", "units": 8, "coverage": 67, "focus": "Industrial Area Support"}
    ]

    patrol_recommendations = [
        "Deploy 4 additional beat officers to Central Chennai during peak evening hours.",
        "Increase mobile patrol frequency around transport hubs and nightlife corridors.",
        "Coordinate with local civic services for street lighting inspection in low-coverage zones.",
        "Prioritize rapid-response units for high-severity districts based on recent incident clusters."
    ]

    return render_template('patrols.html', patrol_zones=patrol_zones, patrol_recommendations=patrol_recommendations)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))
