import os
import librosa
import soundfile as sf
import numpy as np

PROCESSED_DATA_ROOT = "processed_dataset"
TARGET_SR = 22050
TARGET_DURATION = 5.0

def verify_files():
    print("=== Verifying Processed Files ===")
    
    total_files = 0
    valid_files = 0
    
    for root, dirs, files in os.walk(PROCESSED_DATA_ROOT):
        for file in files:
            if not file.endswith('.wav'):
                continue
                
            path = os.path.join(root, file)
            total_files += 1
            
            try:
                y, sr = sf.read(path)
                duration = len(y) / sr
                
                # Allow small tolerance for float precision
                if sr != TARGET_SR:
                    print(f"[FAIL] {file}: SR={sr} (Expected {TARGET_SR})")
                    continue
                    
                if not np.isclose(duration, TARGET_DURATION, atol=0.01):
                    # Sometimes encoding adds samples, check stricter if needed
                    # but <0.01s diff is usually fine.
                    print(f"[FAIL] {file}: Duration={duration:.4f}s")
                    continue
                    
                valid_files += 1
            except Exception as e:
                print(f"[ERROR] Could not read {file}: {e}")

    print("-" * 30)
    print(f"Total Files Checked: {total_files}")
    print(f"Valid Files (5s, 22kHz): {valid_files}")
    
    if total_files == valid_files and total_files > 0:
        print("Dataset Verification: PASSED")
    else:
        print("Dataset Verification: FAILED or EMPTY")

if __name__ == "__main__":
    verify_files()
