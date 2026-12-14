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
