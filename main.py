import pandas as pd
from preprocess import preprocess_data
from model import build_model
from train import train_model
from evaluate import evaluate_model

# Load dataset
df = pd.read_csv(r'D:\genre_final\genre_final\features_3_sec_generated.csv')

# Preprocess data
X_train, X_dev, X_test, y_train, y_dev, y_test = preprocess_data(df)

# Build model (BiLSTM + Attention)
model = build_model(X_train.shape[1])

# Train model
model, history = train_model(X_train, y_train, X_dev, y_dev, epochs=70, optimizer='adam')

# Save trained model
model.save("genre_classification_bilstm_attention.h5")
print("\nModel training completed and saved as 'genre_classification_bilstm_attention.h5'.")

# Evaluate the model
evaluate_model("genre_classification_bilstm_attention.h5", X_test, y_test)
