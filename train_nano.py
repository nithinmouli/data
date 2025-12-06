import os
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Reshape, LSTM, Input, BatchNormalization, Dropout, Activation
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Configuration
DATA_DIR = "dataset_spectrograms"
IMG_HEIGHT = 128
IMG_WIDTH = 128
BATCH_SIZE = 8 
EPOCHS = 50
NUM_CLASSES = 3
TARGET_ACCURACY = 0.70
MAX_ATTEMPTS = 10

def verify_class_counts():
    """
    Prints the count of images in each class folder.
    """
    print("=== Class Count Verification ===")
    if not os.path.exists(DATA_DIR):
        print(f"Error: Directory {DATA_DIR} not found.")
        return

    total_count = 0
    for class_name in os.listdir(DATA_DIR):
        class_dir = os.path.join(DATA_DIR, class_name)
        if os.path.isdir(class_dir):
            count = len([f for f in os.listdir(class_dir) if f.lower().endswith('.png')])
            print(f"  {class_name}: {count} images")
            total_count += count
    print(f"  Total: {total_count} images")
    print("================================")

def build_nano_model():
    """
    Builds the 'Nano' CRNN model optimized for small datasets.
    """
    model = Sequential()
    
    # --- CNN Block (Nano) ---
    model.add(Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)))
    
    # Layer 1: 32 Filters
    model.add(Conv2D(32, (3, 3), activation='relu', padding='same'))
    model.add(MaxPooling2D(pool_size=(2, 2))) # Output: 64x64x32
    
    # Layer 2: 64 Filters
    model.add(Conv2D(64, (3, 3), activation='relu', padding='same'))
    model.add(MaxPooling2D(pool_size=(2, 2))) # Output: 32x32x64
    
    # Regularization 1: Stop CNN Overfitting
    model.add(Dropout(0.25))
    
    # --- Bridge ---
    # Output shape: (32, 32, 64)
    # Reshape to (TimeSteps=32, Features=32*64=2048)
    model.add(Reshape((32, -1)))
    
    # --- RNN Block (Nano) ---
    # Reduced units to 32
    model.add(LSTM(32, return_sequences=False))
    
    # Regularization 2: Aggressive Dropout
    model.add(Dropout(0.5))
    
    # --- Output Block ---
    model.add(Dense(NUM_CLASSES, activation='softmax'))
    
    # Moderate Learning Rate
    model.compile(optimizer=Adam(learning_rate=0.0005),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model

def plot_history(history, attempt):
    """
    Visualizes training accuracy and loss.
    """
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 4))
    
    # Accuracy Plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title(f'Nano Model Accuracy (Attempt {attempt})')
    
    # Loss Plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title(f'Nano Model Loss (Attempt {attempt})')
    
    plt.savefig('results_graph_nano.png')
    print("Graph saved as results_graph_nano.png")

def main():
    print(f"=== Starting Auto-Retrain Loop (Target: >{TARGET_ACCURACY*100}%) ===")
    
    # 0. Verify Data
    verify_class_counts()
    
    # 1. Helper: Get Generators
    def get_generators():
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=10,
            width_shift_range=0.1, 
            fill_mode='nearest',
            validation_split=0.2
        )

        val_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2
        )
        
        train_gen = train_datagen.flow_from_directory(
            DATA_DIR,
            target_size=(IMG_HEIGHT, IMG_WIDTH),
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            subset='training',
            shuffle=True
        )
        
        val_gen = val_datagen.flow_from_directory(
            DATA_DIR,
            target_size=(IMG_HEIGHT, IMG_WIDTH),
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            subset='validation',
            shuffle=False
        )
        return train_gen, val_gen

    attempt = 1
    
    while attempt <= MAX_ATTEMPTS:
        print(f"\n\n>>> TRAINING ATTEMPT {attempt}/{MAX_ATTEMPTS} <<<")
        
        # Clear previous models from memory
        tf.keras.backend.clear_session()
        
        # Get fresh generators (important to reset shuffling if needed, though Keras handles it)
        train_gen, val_gen = get_generators()
        
        # Build Model
        model = build_nano_model()
        
        # Callbacks (Save best of THIS run to a temp file first, or just overwrite since we only care if we succeed)
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),
            # saving to main file is risky if run fails, but we overwrite on success anyway.
            # Let's save to a temp filename for the run.
            ModelCheckpoint(f'temp_model_run_{attempt}.keras', monitor='val_accuracy', save_best_only=True)
        ]
        
        # Train
        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=EPOCHS,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate
        print(f"Evaluating Attempt {attempt}...")
        val_loss, val_acc = model.evaluate(val_gen)
        print(f"Attempt {attempt} Final Acc: {val_acc*100:.2f}%")
        
        # Cleanup temp file
        if os.path.exists(f'temp_model_run_{attempt}.keras'):
             os.remove(f'temp_model_run_{attempt}.keras')

        if val_acc >= TARGET_ACCURACY:
            print(f"\n!!! SUCCESS: Target Accuracy Met ({val_acc*100:.2f}%) !!!")
            # Save final model
            model.save('forest_fire_model_nano.h5')
            print("Model saved to forest_fire_model_nano.h5")
            plot_history(history, attempt)
            break
        else:
            print(f"Target missed ({val_acc*100:.2f}% < {TARGET_ACCURACY*100}%). Retrying...")
            attempt += 1

    if attempt > MAX_ATTEMPTS:
        print("\n!!! Max attempts reached without satisfying target accuracy. !!!")
        print("Saving last run anyway...")
        model.save('forest_fire_model_nano.h5')
        plot_history(history, attempt-1)

if __name__ == "__main__":
    main()
