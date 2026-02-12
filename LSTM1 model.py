from tensorflow.keras.models import Sequential
import numpy as np
from sklearn.model_selection import train_test_split

def train_model(model, X, y, epochs=50, batch_size=32, validation_split=0.1):
    """
    Train the LSTM model and save it.
    Args:
        model: Compiled Keras model.
        X (np.array): Input sequences.
        y (np.array): Target values.
        epochs (int): Number of training epochs.
        batch_size (int): Batch size for training.
        validation_split (float): Fraction of data for validation.
    Returns:
        history: Training history object.
    """
    # Split into train and test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    # Train
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        verbose=1
    )
    
    # Evaluate
    loss, mae = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss: {loss:.4f}, Test MAE: {mae:.4f}")
    
    # Save model
    model.save('lstm_model.h5')
    
    return history

if __name__ == "__main__":
    # Load preprocessed data
    X = np.load('X.npy')
    y = np.load('y.npy')
    
    # Load model
    from model import build_lstm_model
    model = build_lstm_model(seq_length=X.shape[1], n_features=X.shape[2])
    
    # Train
    try:
        history = train_model(model, X, y)
    except Exception as e:
        print(f"Training error: {e}")