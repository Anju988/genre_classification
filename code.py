#convert
import os
import librosa
import numpy as np
import pandas as pd
from glob import glob

# Directory containing audio files (organized in subfolders by genre)
AUDIO_DIR = r"C:\Users\Administrator\Desktop\genre\Dataset\genres_original"

# Output CSV file
CSV_OUTPUT = r"C:\Users\Administrator\Desktop\genre\features_3_sec_generated.csv"

# Function to extract features from an audio segment
def extract_features(y, sr):
    try:
        # Extracting mean and variance for required features
        chroma_stft = librosa.feature.chroma_stft(y=y, sr=sr)
        rms = librosa.feature.rms(y=y)
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        zero_crossing_rate = librosa.feature.zero_crossing_rate(y=y)
        harmony, perceptr = librosa.effects.hpss(y)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        
        # Extracting 20 MFCCs
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        
        # Combine all features (mean and variance where applicable)
        features = [
            chroma_stft.mean(), chroma_stft.var(),
            rms.mean(), rms.var(),
            spectral_centroid.mean(), spectral_centroid.var(),
            spectral_bandwidth.mean(), spectral_bandwidth.var(),
            rolloff.mean(), rolloff.var(),
            zero_crossing_rate.mean(), zero_crossing_rate.var(),
            harmony.mean(), harmony.var(),
            perceptr.mean(), perceptr.var(),
            tempo
        ]
        
        # Append MFCCs
        for i in range(20):
            features.append(mfccs[i].mean())
            features.append(mfccs[i].var())
        
        return features
    except Exception as e:
        print(f"❌ Feature extraction failed: {e}")
        return None

# Process all audio files
data = []
skipped_files = 0

audio_files = glob(os.path.join(AUDIO_DIR, "*", "*.wav"))

if not audio_files:
    print(f"❌ No audio files found in {AUDIO_DIR}. Check the path.")
    exit()

for file_path in audio_files:
    file_name = os.path.basename(file_path)
    label = os.path.basename(os.path.dirname(file_path))
    
    try:
        y, sr = librosa.load(file_path, sr=None)
        
        if len(y) == 0:
            print(f"⚠️ Skipping {file_name} (empty or silent audio)")
            skipped_files += 1
            continue
        
        total_length = len(y) / sr
        segment_length = 3 * sr
        num_segments = len(y) // segment_length
        
        for i in range(num_segments):
            start = i * segment_length
            end = start + segment_length
            y_segment = y[start:end]
            
            if len(y_segment) < segment_length:
                continue
            
            features = extract_features(y_segment, sr)
            if features is None:
                continue
            
            row = [file_name, total_length] + features + [label]
            data.append(row)
    except Exception as e:
        print(f"❌ Skipping {file_name} due to error: {e}")
        skipped_files += 1
        continue

if not data:
    print("⚠️ No valid audio files processed. Exiting without saving CSV.")
    exit()

columns = ["filename", "length", "chroma_stft_mean", "chroma_stft_var", "rms_mean", "rms_var",
           "spectral_centroid_mean", "spectral_centroid_var", "spectral_bandwidth_mean", "spectral_bandwidth_var",
           "rolloff_mean", "rolloff_var", "zero_crossing_rate_mean", "zero_crossing_rate_var", 
           "harmony_mean", "harmony_var", "perceptr_mean", "perceptr_var", "tempo"]

for i in range(1, 21):
    columns.append(f"mfcc{i}_mean")
    columns.append(f"mfcc{i}_var")

columns.append("label")

df = pd.DataFrame(data, columns=columns)
df.to_csv(CSV_OUTPUT, index=False)

print(f"✅ CSV file saved: {CSV_OUTPUT}")
print(f"🔍 Skipped {skipped_files} problematic files.")

#preprocess
## preprocess.py
import numpy as np
import pandas as pd
import sklearn.preprocessing as skp
import sklearn.model_selection as skms
from ast import literal_eval

def preprocess_data(df, seed=12):
    # Encode labels
    label_index = {label: idx for idx, label in enumerate(df.label.unique())}
    df.label = df.label.map(label_index)

    # Shuffle dataset
    df_shuffle = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    # Drop non-feature columns
    df_shuffle.drop(['filename', 'length'], axis=1, inplace=True)

    # Separate labels and features
    df_y = df_shuffle.pop('label')
    df_X = df_shuffle

    # Convert string numbers or list-like values to floats
    def convert(value):
        if isinstance(value, str) and value.startswith("[") and value.endswith("]"):
            return float(literal_eval(value)[0])  # Extracts single value from list-like string
        return float(value)  # Ensure numeric type

    df_X = df_X.applymap(convert)

    # Split dataset
    X_train, X_test_valid, y_train, y_test_valid = skms.train_test_split(
        df_X, df_y, train_size=0.7, random_state=seed, stratify=df_y)
    X_dev, X_test, y_dev, y_test = skms.train_test_split(
        X_test_valid, y_test_valid, train_size=0.66, random_state=seed, stratify=y_test_valid)

    # Normalize using StandardScaler
    scaler = skp.StandardScaler()
    X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_dev = pd.DataFrame(scaler.transform(X_dev), columns=X_dev.columns)  # Fixed incorrect column names
    X_test = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)  # Fixed incorrect column names

    return X_train, X_dev, X_test, y_train, y_dev, y_test



#model.py
## model.py
import keras as k
import tensorflow as tf
from tensorflow.keras.layers import Dense, LSTM, Bidirectional, Attention, Input, Dropout
from tensorflow.keras.models import Model

def attention_layer(inputs):
    """
    Attention Mechanism: Computes attention scores and applies them to the input.
    """
    query = Dense(64, activation="tanh")(inputs)
    attention_scores = Dense(1, activation="softmax")(query)
    attention_output = tf.multiply(inputs, attention_scores)
    return attention_output

def build_model(input_shape):
    """
    Builds a BiLSTM model with an Attention Mechanism for genre classification.
    """
    inputs = Input(shape=(input_shape,))
    
    # Expand dims for LSTM input
    x = tf.expand_dims(inputs, axis=-1)

    # BiLSTM layer
    x = Bidirectional(LSTM(128, return_sequences=True, dropout=0.3, recurrent_dropout=0.2))(x)

    # Attention mechanism
    x = attention_layer(x)
    
    # Flatten and Dense layers
    x = tf.keras.layers.Flatten()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    x = Dense(64, activation='relu')(x)
    
    # Output layer
    outputs = Dense(10, activation='softmax')(x)
    
    model = Model(inputs=inputs, outputs=outputs)
    
    return model



#train.py
## train.py
from model import build_model
import keras as k
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

def train_model(X_train, y_train, X_dev, y_dev, epochs=70, optimizer='adam'):
    ACCURACY_THRESHOLD = 0.94
    
    class MyCallback(k.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if logs and logs.get('val_accuracy', 0) > ACCURACY_THRESHOLD:
                print("\n\nStopping training as we have reached accuracy threshold!")
                self.model.stop_training = True
    
    model = build_model(X_train.shape[1])
    model.compile(optimizer=optimizer, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    # Early Stopping to prevent overfitting (patience=5)
    early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)
    
    # Model Checkpoint to save the best model
    checkpoint = ModelCheckpoint("best_model.h5", monitor='val_accuracy', save_best_only=True, verbose=1)
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_dev, y_dev),
        epochs=epochs,
        batch_size=128,
        callbacks=[MyCallback(), early_stopping, checkpoint]
    )
    
    print("Training complete. Best model saved as 'best_model.h5'.")
    
    return model, history



#main.py
import pandas as pd
from preprocess import preprocess_data
from model import build_model
from train import train_model
from evaluate import evaluate_model

# Load dataset
df = pd.read_csv(r'C:\Users\Administrator\Desktop\genre\features_3_sec_generated.csv')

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


#evaluate.py
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, f1_score

def evaluate_model(model_path, X_test, y_test):
    # Load trained model
    model = tf.keras.models.load_model(model_path)
    
    # Evaluate model on test data
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=2)
    print(f"\nTest Accuracy: {test_acc * 100:.2f}%")
    
    # Predictions
    y_pred = np.argmax(model.predict(X_test), axis=1)
    
    # Ensure `y_test` is in the correct format
    if len(y_test.shape) > 1 and y_test.shape[1] > 1:  
        y_true = np.argmax(y_test, axis=1)  # Convert one-hot to class indices
    else:
        y_true = y_test  # Already in label format
    
    # Generate confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Save confusion matrix plot
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.savefig("confusion_matrix.png")
    print("Confusion matrix saved as 'confusion_matrix.png'.")

    # Classification report
    class_report = classification_report(y_true, y_pred, output_dict=True)
    report_df = pd.DataFrame(class_report).transpose()
    report_df.to_csv("classification_report.csv", index=True)
    print("Classification report saved as 'classification_report.csv'.")

    # Compute F1-score
    f1 = f1_score(y_true, y_pred, average='weighted')
    print(f"Weighted F1 Score: {f1:.4f}")

    return test_acc, f1
