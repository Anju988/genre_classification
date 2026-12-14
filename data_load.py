import pandas as pd

# File path to dataset
file_path = r"C:\Users\Administrator\Desktop\genre\features_3_sec_generated.csv"



df = pd.read_csv(file_path)

print(f"Dataset shape: {df.shape}")  # Print dataset shape

        # Check if 'label' column exists before printing class counts
if 'label' in df.columns:
            print("\nCount of samples per class:")
            print(df['label'].value_counts().reset_index().rename(columns={'index': 'Class', 'label': 'Count'}))
else:
        print("\nWarning: 'label' column not found in the dataset!")

      
