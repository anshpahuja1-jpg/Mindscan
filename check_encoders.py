import joblib

encoders = joblib.load('encoders.joblib')
for col, le in encoders.items():
    print(f"\n{col}:")
    print(list(le.classes_))