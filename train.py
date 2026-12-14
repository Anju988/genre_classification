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
