import os
import requests
import json
import librosa
import soundfile as sf
import numpy as np
from scipy.signal import butter, sosfilt

# Configuration
RAW_DATA_ROOT = "dataset_raw"
PROCESSED_DATA_ROOT = "processed_dataset"
SR = 22050
DURATION_SECONDS = 5
MAX_FILES_PER_SPECIES = 60
API_KEY = "3af50e3424af8159f34cfd1a703c4b8df9bff06f"

SPECIES_LIST = [
    "Aegithina tiphia", 
    "Prinia familiaris", 
    "Pycnonotus goiavier", 
    "Zosterops palpebrosus"
]

# Classes
CLASS_MAP = {
    0: "0_Normal",
    1: "1_Distress",
    2: "2_Fire"
}

def create_directories():
    """Create directory structures for raw and processed data."""
    for root in [RAW_DATA_ROOT, PROCESSED_DATA_ROOT]:
        if not os.path.exists(root):
            os.makedirs(root)
        for class_name in CLASS_MAP.values():
            path = os.path.join(root, class_name)
            if not os.path.exists(path):
                os.makedirs(path)

def download_file(url, filepath):
    """Download file if it doesn't exist."""
    if os.path.exists(filepath):
        print(f"  [Skip] {os.path.basename(filepath)} exists.")
        return True
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }
    
    try:
        print(f"  [Download] {os.path.basename(filepath)}...")
        # Timeout increased for reliability
        response = requests.get(url, headers=headers, stream=True, timeout=30)
        response.raise_for_status()
        with open(filepath, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        return True
    except Exception as e:
        print(f"  [Error] Failed to download {url}: {e}")
        if os.path.exists(filepath):
            os.remove(filepath)
        return False

def fetch_xeno_canto(class_id, query_type):
    """Fetch files from Xeno-Canto for specified class."""
    class_name = CLASS_MAP[class_id]
    base_url = "https://xeno-canto.org/api/3/recordings"
    qualities = ["q:A", "q:B"] # Prioritize A, then B
    
    print(f"\n--- Fetching {class_name} Data (Xeno-Canto) ---")
    
    for species in SPECIES_LIST:
        print(f"\nProcessing Species: {species}")
        saved_count = 0
        
        # Iterate qualities to prioritize high quality
        for quality in qualities:
            if saved_count >= MAX_FILES_PER_SPECIES:
                break
                
            query_str = f'sp:"{species}" {quality} type:{query_type}'
            params = {
                'query': query_str,
                'key': API_KEY
            }
            
            try:
                response = requests.get(base_url, params=params, timeout=15)
                if response.status_code != 200:
                    print(f"  [API Error] {response.status_code}")
                    continue
                    
                data = response.json()
                recordings = data.get('recordings', [])
                print(f"  Query '{query_type}' ({quality}): Found {len(recordings)} recordings")
                
                for rec in recordings:
                    if saved_count >= MAX_FILES_PER_SPECIES:
                        break
                    
                    file_url = rec.get('file')
                    if not file_url:
                        continue
                    
                    # Naming: Species_ID.mp3
                    file_id = rec.get('id')
                    safe_species = species.replace(' ', '_')
                    filename = f"{safe_species}_{file_id}.mp3"
                    raw_path = os.path.join(RAW_DATA_ROOT, class_name, filename)
                    
                    if download_file(file_url, raw_path):
                        saved_count += 1
                        # Process immediately after download
                        process_audio(raw_path, class_name)
                        
            except Exception as e:
                print(f"  [Exception] {e}")

def fetch_esc50_fire():
    """Fetch Fire sounds from ESC-50."""
    class_name = CLASS_MAP[2]
    print(f"\n--- Fetching {class_name} Data (ESC-50) ---")
    
    api_url = "https://api.github.com/repos/karolpiczak/ESC-50/contents/audio"
    try:
        response = requests.get(api_url, timeout=15)
        response.raise_for_status()
        files = response.json()
        
        # Filter for category 12 (Crackling Fire) -> filename ends with -12.wav
        fire_files = [f for f in files if f['name'].endswith('-12.wav')]
        print(f"  Found {len(fire_files)} fire files.")
        
        for file_info in fire_files:
            download_url = file_info['download_url']
            filename = file_info['name']
            raw_path = os.path.join(RAW_DATA_ROOT, class_name, filename)
            
            if download_file(download_url, raw_path):
                process_audio(raw_path, class_name)
                
    except Exception as e:
        print(f"  [Error] ESC-50 fetch failed: {e}")

# --- Preprocessing Logic ---

def butter_highpass_sos(cutoff, fs, order=5):
    """Design highpass filter."""
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    sos = butter(order, normal_cutoff, btype='high', analog=False, output='sos')
    return sos

def butter_highpass_filter(data, cutoff, fs, order=5):
    """Apply highpass filter."""
    sos = butter_highpass_sos(cutoff, fs, order=order)
    y = sosfilt(sos, data)
    return y

def process_audio(input_path, class_name):
    """
    1. Load (sr=22050)
    2. High-Pass Filter (1000Hz)
    3. Onset Detection (Smart Trim)
    4. Duration Standardization (5s)
    5. Save
    """
    filename = os.path.basename(input_path)
    output_filename = os.path.splitext(filename)[0] + ".wav"
    output_path = os.path.join(PROCESSED_DATA_ROOT, class_name, output_filename)
    
    # Skip if processed file exists
    if os.path.exists(output_path):
        return

    try:
        print(f"  [Processing] {filename}...")
        
        # 1. Load
        y, sr = librosa.load(input_path, sr=SR)
        
        # 2. High-Pass Filter (1000Hz)
        # Remove wind/rumble
        y_filtered = butter_highpass_filter(y, cutoff=1000, fs=sr, order=5)
        
        # 3. Onset Detection (Smart Trim)
        # Use filtered audio to find vocalization start, apply to ORIGINAL y
        # top_db=20 as requested
        # trim returns: (trimmed_audio, index_tuple)
        _, index = librosa.effects.trim(y_filtered, top_db=20)
        start_idx, end_idx = index
        print(f"    Onset found at {start_idx/sr:.2f}s")
        
        # Apply indices to original audio to preserve sound quality
        y_trimmed = y[start_idx:end_idx]
        
        # 4. Duration Standardization (5s)
        target_length = DURATION_SECONDS * sr
        current_length = len(y_trimmed)
        
        if current_length > target_length:
            # Crop to first 5 seconds from onset
            y_final = y_trimmed[:target_length]
        else:
            # Pad or Loop
            # Request says: "Pad the end with zeros... or loop"
            # We will pad with zeros for simplicity and clean signal
            padding = target_length - current_length
            y_final = np.pad(y_trimmed, (0, padding), 'constant')
            
        # 5. Save
        sf.write(output_path, y_final, sr)
        
    except Exception as e:
        print(f"  [Process Error] Could not process {input_path}: {e}")

def main():
    print("=== Starting Unified Data Pipeline ===")
    create_directories()
    
    # Class 0: Normal (Song)
    fetch_xeno_canto(0, "song")
    
    # Class 1: Distress (Alarm)
    fetch_xeno_canto(1, "alarm")
    
    # Class 2: Fire
    fetch_esc50_fire()
    
    print("\n=== Pipeline Complete ===")
    print(f"Processed data available in: {PROCESSED_DATA_ROOT}")

if __name__ == "__main__":
    main()
