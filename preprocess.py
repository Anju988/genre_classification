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
