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
