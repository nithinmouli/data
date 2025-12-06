import os
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt

# Configuration
INPUT_ROOT = "processed_dataset"
OUTPUT_ROOT = "dataset_spectrograms"

# Signal Processing Parameters
SR = 22050
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128

def create_directories():
    """Create output directory structure matching input."""
    if not os.path.exists(OUTPUT_ROOT):
        os.makedirs(OUTPUT_ROOT)
    
    # Mirror subdirectories
    if os.path.exists(INPUT_ROOT):
        for class_name in os.listdir(INPUT_ROOT):
            input_class_dir = os.path.join(INPUT_ROOT, class_name)
            if os.path.isdir(input_class_dir):
                output_class_dir = os.path.join(OUTPUT_ROOT, class_name)
                if not os.path.exists(output_class_dir):
                    os.makedirs(output_class_dir)

def generate_spectrogram(filepath, output_path):
    """
    Convert audio file to Mel-Spectrogram and save as image.
    Characteristics: Log-Scale, No Axes, Magma Colormap.
    """
    if os.path.exists(output_path):
        return

    try:
        # Load audio
        y, sr = librosa.load(filepath, sr=SR)
        
        # Calculate Mel Spectrogram
        S = librosa.feature.melspectrogram(
            y=y, 
            sr=sr, 
            n_fft=N_FFT, 
            hop_length=HOP_LENGTH, 
            n_mels=N_MELS
        )
        
        # Convert to Log-dB scale
        S_db = librosa.power_to_db(S, ref=np.max)
        
        # Save as image using matplotlib.imsave
        # This saves the matrix directly as an image, avoiding axes/labels/borders complications
        plt.imsave(output_path, S_db, cmap='magma', origin='lower')
        
        print(f"  [Saved] {os.path.basename(output_path)}")
        
    except Exception as e:
        print(f"  [Error] Failed to process {filepath}: {e}")

def main():
    print("=== Starting Spectrogram Generation ===")
    create_directories()
    
    processed_count = 0
    
    for root, dirs, files in os.walk(INPUT_ROOT):
        for file in files:
            if not file.endswith('.wav'):
                continue
            
            input_path = os.path.join(root, file)
            
            # Determine output path
            # Get relative path to maintain structure
            rel_path = os.path.relpath(root, INPUT_ROOT)
            output_dir = os.path.join(OUTPUT_ROOT, rel_path)
            
            # Change extension to .png
            output_filename = os.path.splitext(file)[0] + ".png"
            output_path = os.path.join(output_dir, output_filename)
            
            generate_spectrogram(input_path, output_path)
            processed_count += 1
            
            if processed_count % 10 == 0:
                print(f"Processed {processed_count} files...")
    
    print(f"\n=== Completed! ===")
    print(f"Total Spectrograms Generated: {processed_count}")
    print(f"Output Directory: {OUTPUT_ROOT}")

if __name__ == "__main__":
    main()
