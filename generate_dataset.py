import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import os

# Project parameters
NUM_RECORDS = 1000
START_DATE = datetime(2019, 1, 1)
END_DATE = datetime(2024, 12, 31)

# Chennai Zones and Districts with rough central coordinates
districts_info = {
    # Central
    "Mylapore": {"zone": "Central", "lat": 13.0368, "lon": 80.2676, "com": False},
    "Nungambakkam": {"zone": "Central", "lat": 13.0630, "lon": 80.2396, "com": True},
    "Triplicane": {"zone": "Central", "lat": 13.0569, "lon": 80.2785, "com": True},
    "Egmore": {"zone": "Central", "lat": 13.0784, "lon": 80.2589, "com": True},
    # South
    "Adyar": {"zone": "South", "lat": 13.0012, "lon": 80.2565, "com": False},
    "Velachery": {"zone": "South", "lat": 12.9775, "lon": 80.2229, "com": False},
    "Tambaram": {"zone": "South", "lat": 12.9249, "lon": 80.1328, "com": False},
    "T.Nagar": {"zone": "South", "lat": 13.0418, "lon": 80.2341, "com": True},
    "Guindy": {"zone": "South", "lat": 13.0033, "lon": 80.2201, "com": True},
    # North
    "Royapuram": {"zone": "North", "lat": 13.1118, "lon": 80.2974, "com": False},
    "Perambur": {"zone": "North", "lat": 13.1106, "lon": 80.2450, "com": False},
    "Tiruvottiyur": {"zone": "North", "lat": 13.1593, "lon": 80.3023, "com": False},
    "Washermanpet": {"zone": "North", "lat": 13.1090, "lon": 80.2858, "com": True},
    # East
    "Thiruvanmiyur": {"zone": "East", "lat": 12.9866, "lon": 80.2606, "com": False},
    "Besant Nagar": {"zone": "East", "lat": 13.0003, "lon": 80.2736, "com": False},
    "Marina": {"zone": "East", "lat": 13.0500, "lon": 80.2824, "com": False},
    # West
    "Anna Nagar": {"zone": "West", "lat": 13.0850, "lon": 80.2101, "com": True},
    "K.K. Nagar": {"zone": "West", "lat": 13.0366, "lon": 80.1977, "com": False},
    "Porur": {"zone": "West", "lat": 13.0382, "lon": 80.0538, "com": False},
    "Ambattur": {"zone": "West", "lat": 13.1143, "lon": 80.1428, "com": True},
}

crime_types = ["Theft", "Robbery", "Assault", "Burglary", "Fraud", "Kidnapping", "Murder", "Eve-teasing", "Vehicle-theft", "Drug-offense"]
weather_conditions = ["Clear", "Rainy", "Foggy", "Hot"]
pop_density = ["Low", "Medium", "High", "Very High"]
street_lighting_opts = ["Poor", "Moderate", "Good"]

# Helper to generate random date between dates
def random_date_time():
    time_between_dates = END_DATE - START_DATE
    days_between_dates = time_between_dates.days
    random_number_of_days = random.randrange(days_between_dates)
    rand_date = START_DATE + timedelta(days=random_number_of_days)
    
    # Add random hours, minutes, seconds
    h = random.randint(0, 23)
    m = random.randint(0, 59)
    s = random.randint(0, 59)
    dt = rand_date.replace(hour=h, minute=m, second=s)
    
    return dt

def generate_crime():
    dt = random_date_time()
    
    # Base geography
    district = random.choice(list(districts_info.keys()))
    info = districts_info[district]
    zone = info["zone"]
    
    # Generate coordinates centered around district
    lat = info["lat"] + np.random.normal(0, 0.015)
    lon = info["lon"] + np.random.normal(0, 0.015)
    
    # Time components
    d_date = dt.strftime("%Y-%m-%d")
    d_time = dt.strftime("%H:%M:%S")
    hour = dt.hour
    day_name = dt.strftime("%A")
    day_num = dt.weekday() # 0 = Mon, 6 = Sun
    month = dt.month
    year = dt.year
    
    is_weekend = 1 if day_num >= 5 else 0
    is_night = 1 if (hour >= 19 or hour <= 5) else 0
    
    # Festivals (Pongal roughly mid-Jan, Diwali roughly Oct/Nov, New Year is Jan 1)
    is_festival_day = 0
    if (month == 1 and 13 <= dt.day <= 16) or (month in [10, 11] and 15 <= dt.day <= 25) or (month == 1 and dt.day == 1) or (month == 12 and dt.day == 31):
        is_festival_day = 1
        
    weather = random.choice(weather_conditions)
    
    # Context features
    nearby_ps_dist = round(random.uniform(0.5, 6.0), 2)
    density = random.choice(pop_density) if info["com"] else random.choice(["Low", "Medium"])
    lighting = random.choice(street_lighting_opts)
    unemp_index = round(random.uniform(0.05, 0.4), 2)
    alcohol_nearby = random.choice([0, 1])

    # Crime occurrence rules
    # 1. Higher theft at night in T.Nagar, Anna Nagar
    # 2. Higher assault near Royapuram, Perambur on weekends
    # 3. Spikes in festival seasons
    # 4. Rainy weather -> lower street crime (Theft, Robbery, Assault), higher vehicle-theft
    
    weights = {c: 1.0 for c in crime_types}
    
    # Rule 1
    if district in ["T.Nagar", "Anna Nagar"] and is_night:
        weights["Theft"] *= 3.0
        weights["Robbery"] *= 2.0
        
    # Rule 2
    if district in ["Royapuram", "Perambur"] and is_weekend:
        weights["Assault"] *= 4.0
        
    # Rule 3: Spikes during festivals (Theft, Robbery)
    if is_festival_day:
        weights["Theft"] *= 2.0
        weights["Robbery"] *= 2.0
        
    # Rule 4: Weather
    if weather == "Rainy":
        weights["Theft"] *= 0.5
        weights["Robbery"] *= 0.5
        weights["Assault"] *= 0.5
        weights["Vehicle-theft"] *= 3.0
    elif weather == "Hot":
        weights["Assault"] *= 1.5
    elif weather == "Foggy":
        weights["Burglary"] *= 1.5
        weights["Vehicle-theft"] *= 1.5
        
    # Convert weights to probabilities
    total_w = sum(weights.values())
    probs = [weights[c]/total_w for c in crime_types]
    
    c_type = np.random.choice(crime_types, p=probs)
    
    # Severity
    severity_map = {
        "Murder": (8, 10), "Assault": (5, 9), "Kidnapping": (8, 10),
        "Robbery": (6, 8), "Burglary": (5, 8), "Theft": (3, 6),
        "Fraud": (4, 7), "Eve-teasing": (2, 5), "Vehicle-theft": (4, 7),
        "Drug-offense": (6, 9)
    }
    s_min, s_max = severity_map[c_type]
    severity = random.randint(s_min, s_max)
    
    # Crime occurred flag (all these are crimes, so 1)
    crime_occur = 1

    return {
        "date": d_date,
        "time": d_time,
        "hour": hour,
        "day_of_week": day_name,
        "month": month,
        "year": year,
        "latitude": round(lat, 6),
        "longitude": round(lon, 6),
        "zone": zone,
        "district": district,
        "crime_type": c_type,
        "crime_severity": severity,
        "weather": weather,
        "is_festival_day": is_festival_day,
        "is_weekend": is_weekend,
        "is_night": is_night,
        "nearby_police_station_distance_km": nearby_ps_dist,
        "population_density": density,
        "street_lighting": lighting,
        "unemployment_index": unemp_index,
        "alcohol_outlet_nearby": alcohol_nearby,
        "crime_occurred": crime_occur
    }

def main():
    print(f"Generating {NUM_RECORDS} crime records...")
    data = []
    for i in range(1, NUM_RECORDS + 1):
        record = generate_crime()
        record["crime_id"] = f"CR{i:06d}"
        # Store in preferred order
        ordered_record = {
            "crime_id": record["crime_id"],
            "date": record["date"], "time": record["time"], "hour": record["hour"],
            "day_of_week": record["day_of_week"], "month": record["month"], "year": record["year"],
            "latitude": record["latitude"], "longitude": record["longitude"],
            "zone": record["zone"], "district": record["district"],
            "crime_type": record["crime_type"], "crime_severity": record["crime_severity"],
            "weather": record["weather"], "is_festival_day": record["is_festival_day"],
            "is_weekend": record["is_weekend"], "is_night": record["is_night"],
            "nearby_police_station_distance_km": record["nearby_police_station_distance_km"],
            "population_density": record["population_density"], "street_lighting": record["street_lighting"],
            "unemployment_index": record["unemployment_index"], "alcohol_outlet_nearby": record["alcohol_outlet_nearby"],
            "crime_occurred": record["crime_occurred"]
        }
        data.append(ordered_record)
        
    df = pd.DataFrame(data)
    
    # Save to CSV
    output_path = "chennai_crime_data.csv"
    df.to_csv(output_path, index=False)
    print(f"Dataset successfully created and saved to {output_path}")

if __name__ == "__main__":
    main()
