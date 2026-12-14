import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

# 🔹 Load training data
TRAIN_CSV_PATH = r"C:\Users\Administrator\Desktop\genre\features_3_sec_generated.csv"
df = pd.read_csv(TRAIN_CSV_PATH)

# 🔹 Drop non-numeric columns (if they exist)
df.drop(columns=["filename", "length", "label"], errors="ignore", inplace=True)

# 🔹 Convert string representations of lists to actual numbers
for col in df.columns:
    df[col] = df[col].astype(str)  # Ensure all values are strings first
    df[col] = df[col].str.replace('[', '', regex=True).str.replace(']', '', regex=True)  # Remove brackets
    df[col] = pd.to_numeric(df[col], errors="coerce")  # Convert to float, setting errors to NaN

# 🔹 Remove NaN values if any exist
df.dropna(inplace=True)

# 🔹 Train the scaler
scaler = StandardScaler()
scaler.fit(df)  # Fit on cleaned numeric data

# 🔹 Save the scaler
joblib.dump(scaler, "scaler.pkl")
print("✅ Scaler saved as 'scaler.pkl'.")
