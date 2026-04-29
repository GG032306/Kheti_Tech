import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle

# Load data
df = pd.read_csv('train.csv')

# Select the features you requested
features = [
    'Soil_Moisture', 'Rainfall_mm', 'Temperature_C', 'Wind_Speed_kmh', 
    'Previous_Irrigation_mm', 'Humidity', 'Soil_Type', 'Sunlight_Hours', 
    'Season', 'Region', 'Soil_pH'
]

X = df[features].copy()
categorical_cols = ['Soil_Type', 'Season', 'Region']

# Encode text data into numbers
encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    encoders[col] = le

# Train models
crop_model = RandomForestClassifier(n_estimators=50, max_depth=10).fit(X, df['Crop_Type'])
irr_model = RandomForestClassifier(n_estimators=50, max_depth=10).fit(X, df['Irrigation_Need'])

# Save everything into a single file
with open('kheti_tech_models.pkl', 'wb') as f:
    pickle.dump({'crop_model': crop_model, 'irr_model': irr_model, 'encoders': encoders}, f)

print("Brain created! File saved as kheti_tech_models.pkl")