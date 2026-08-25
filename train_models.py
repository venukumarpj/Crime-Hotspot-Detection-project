import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, GradientBoostingRegressor
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, accuracy_score, f1_score

def create_target_patrol_units(df):
    """
    Simulate a label for recommended patrol units to train Model 2,
    based on severity and contextual factors.
    """
    units = []
    for _, row in df.iterrows():
        base = 1
        # Severity increases need
        if row['crime_severity'] >= 8:
            base += 3
        elif row['crime_severity'] >= 5:
            base += 1
            
        if row['population_density'] in ['High', 'Very High']:
            base += 1
        if row['is_night'] == 1:
            base += 1
        if row['is_weekend'] == 1:
            base += 1
            
        units.append(base)
    return units

def main():
    print("Loading synthetic dataset...")
    df = pd.read_csv("chennai_crime_data.csv")
    
    # 1. Spatial Hotspot Clustering (KMeans)
    print("Training KMeans for Hotspot Clustering...")
    coords = df[['latitude', 'longitude']]
    kmeans = KMeans(n_clusters=10, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(coords)
    
    os.makedirs('models', exist_ok=True)
    joblib.dump(kmeans, 'models/kmeans_hotspots.pkl')
    
    # Generate simulated deployment target
    df['patrol_units'] = create_target_patrol_units(df)
    
    # 2. Preprocessing
    features = ['hour', 'day_of_week', 'month', 'zone', 'district', 'weather', 
                'is_festival_day', 'is_weekend', 'is_night', 'population_density', 
                'street_lighting', 'alcohol_outlet_nearby']
    
    X = df[features].copy()
    y_crime = df['crime_type']
    y_deploy = df['patrol_units']
    
    # Label Encoding for categorical features
    encoders = {}
    categorical_cols = ['day_of_week', 'zone', 'district', 'weather', 'population_density', 'street_lighting']
    
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        encoders[col] = le
        
    joblib.dump(encoders, 'models/label_encoders.pkl')
    
    crime_le = LabelEncoder()
    y_crime_encoded = crime_le.fit_transform(y_crime)
    joblib.dump(crime_le, 'models/target_encoder.pkl')
    
    # Build models
    X_train, X_test, y_train_crime, y_test_crime, y_train_deploy, y_test_deploy = train_test_split(
        X, y_crime_encoded, y_deploy, test_size=0.2, random_state=42
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, 'models/scaler.pkl')
    
    # ----- MODEL 1: CRIME PREDICTION (Stacking Ensemble) -----
    print("\nTraining Model 1: Crime Prediction Ensemble (RF + LightGBM + XGBoost)...")
    
    estimators = [
        ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
        ('lgb', LGBMClassifier(n_estimators=100, random_state=42, verbose=-1)),
        ('xgb', XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='mlogloss'))
    ]
    
    # Final meta-learner
    clf = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=1000)
    )
    
    clf.fit(X_train_scaled, y_train_crime)
    
    # Evaluation
    preds = clf.predict(X_test_scaled)
    acc = accuracy_score(y_test_crime, preds)
    f1 = f1_score(y_test_crime, preds, average='weighted')
    
    print(f"Model 1 (Crime Prediction) Accuracy: {acc*100:.2f}%")
    print(f"Model 1 (Crime Prediction) F1-Score: {f1*100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test_crime, preds, target_names=crime_le.classes_, zero_division=0))
    
    joblib.dump(clf, 'models/crime_predictor.pkl')
    
    # ----- MODEL 2: POLICE DEPLOYMENT RECOMMENDER (GBR) -----
    print("\nTraining Model 2: Police Deployment Recommender...")
    
    gbr = GradientBoostingRegressor(n_estimators=100, random_state=42)
    gbr.fit(X_train_scaled, y_train_deploy)
    
    deploy_score = gbr.score(X_test_scaled, y_test_deploy)
    print(f"Model 2 (Deployment) R^2 Score: {deploy_score:.4f}")
    
    joblib.dump(gbr, 'models/deployment_recommender.pkl')
    
    print("\nAll models saved successfully to /models/")

if __name__ == "__main__":
    main()
