import joblib
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load the saved model
model = joblib.load(BASE_DIR / "churn_model.pkl")

# Load the selected threshold
threshold = joblib.load(BASE_DIR / "threshold.pkl")

print("ML model loaded successfully!")
print("Selected threshold:", threshold)