import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# =====================
#  Load Dataset
# =====================
df = pd.read_csv("train.csv")

# =====================
#  Preprocessing (Feature Selection)
# =====================
unnecessary_features = ['clock_speed','fc','n_cores','blue', 'three_g', 'four_g', 'wifi', 'touch_screen', 'dual_sim', 'talk_time']
df.drop(columns=unnecessary_features, inplace=True)

# Target and features separate
X = df.drop('price_range', axis=1)
y = df['price_range']

# =====================
# Pipeline Creation
# =====================
numeric_features = X.columns.tolist()

# Numeric transformer (Scaling)
numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

# ColumnTransformer or Preprocessor
preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features)
])

# =====================
# Model Selection & Training
# =====================
# RandomForestClassifier model define
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

# Complete pipeline
rf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', rf_model)
])

# Train-test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model training
rf_pipeline.fit(X_train, y_train)

# =====================
# Evaluation
# =====================
y_pred = rf_pipeline.predict(X_test)

print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# =====================
# Save Model (Pickle)
# =====================
with open("mobile_price_rf_pipeline.pkl", "wb") as f:
    pickle.dump(rf_pipeline, f)

print("✅ Mobile Price Classification pipeline saved as mobile_price_rf_pipeline.pkl")