import os
import requests
import json
import time

# Configuration
DATASET_ROOT = "dataset"
CLASSES = {
    "0_Normal": ["Aegithina tiphia", "Prinia familiaris", "Pycnonotus goiavier", "Zosterops palpebrosus"],
    "1_Distress": ["Aegithina tiphia", "Prinia familiaris", "Pycnonotus goiavier", "Zosterops palpebrosus"],
    "2_Fire": []
}

API_KEY = "3af50e3424af8159f34cfd1a703c4b8df9bff06f"

def create_directories():
    """Create the dataset directory structure."""
    if not os.path.exists(DATASET_ROOT):
        os.makedirs(DATASET_ROOT)
    
    for class_name in CLASSES.keys():
        path = os.path.join(DATASET_ROOT, class_name)
        if not os.path.exists(path):
            os.makedirs(path)
            print(f"Created directory: {path}")
        else:
            print(f"Directory exists: {path}")

def download_file(url, filepath):
    """Download a file from a URL to a specific path with error handling."""
    if os.path.exists(filepath):
        print(f"Skipping {os.path.basename(filepath)}, already exists.")
        return True

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }
    
    try:
        print(f"Downloading {os.path.basename(filepath)}...")
        response = requests.get(url, headers=headers, stream=True, timeout=30)
        response.raise_for_status()
        
        with open(filepath, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        return True
    except Exception as e:
        print(f"Error downloading {url}: {e}")
        if os.path.exists(filepath):
            os.remove(filepath)
        return False

def fetch_xeno_canto(class_folder, species_list, query_filter):
    """Download bird sounds from Xeno-Canto API v3."""
    base_url = "https://xeno-canto.org/api/3/recordings"
    qualities = ["q:A", "q:B"]
    
    for species in species_list:
        count = 0
        target_count = 15 
        
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }

        for quality in qualities:
            if count >= target_count:
                break
            
            # API v3 requires quoting multi-word terms like species names
            # Structure: sp:"Genus species" q:A type:song
            # query = f'sp:"{species}" {quality} {query_filter}'
            
            # Using raw string formatting for query param
            query_str = f'sp:"{species}" {quality} {query_filter}'
            
            params = {
                'query': query_str,
                'key': API_KEY
            }
            
            try:
                print(f"\nFetching metadata for {species} ({class_folder})...")
                print(f"Query: {query_str}")
                
                response = requests.get(base_url, params=params, headers=headers, timeout=15)
                
                if response.status_code != 200:
                    print(f"API Error: {response.status_code} - {response.text}")
                    continue

                data = response.json()
                recordings = data.get('recordings', [])
                print(f"Found {len(recordings)} recordings")
                
                for rec in recordings:
                    if count >= target_count:
                        break
                    
                    file_url = rec.get('file')
                    if not file_url:
                        continue
                        
                    file_id = rec.get('id')
                    safe_species = species.replace(' ', '_')
                    filename = f"{safe_species}_{file_id}.mp3"
                    filepath = os.path.join(DATASET_ROOT, class_folder, filename)
                    
                    if download_file(file_url, filepath):
                        count += 1
                        
            except Exception as e:
                print(f"Failed to fetch metadata for {species}: {e}")

def fetch_esc50_fire(class_folder):
    """Download fire sounds from ESC-50 dataset (GitHub API)."""
    print(f"\nProcessing {class_folder} (Fire sounds)...")
    api_url = "https://api.github.com/repos/karolpiczak/ESC-50/contents/audio"
    
    try:
        print("Fetching ESC-50 file list from GitHub API...")
        response = requests.get(api_url, timeout=10)
        response.raise_for_status()
        files = response.json()
        
        fire_files = [f for f in files if f['name'].endswith('-12.wav')]
        print(f"Found {len(fire_files)} fire audio files.")
        
        for file_info in fire_files:
            download_url = file_info['download_url']
            filename = file_info['name']
            filepath = os.path.join(DATASET_ROOT, class_folder, filename)
            
            download_file(download_url, filepath)
            
    except Exception as e:
        print(f"Error fetching ESC-50 list: {e}")

def main():
    print("Starting dataset generation (Requests + API Key)...")
    create_directories()
    
    # Class 0: Normal (Songs)
    fetch_xeno_canto("0_Normal", CLASSES["0_Normal"], "type:song")
    
    # Class 1: Distress (Call/Alarm)
    fetch_xeno_canto("1_Distress", CLASSES["1_Distress"], "type:call")
    
    # Class 2: Fire
    fetch_esc50_fire("2_Fire")
    
    print("\nDataset generation complete!")

if __name__ == "__main__":
    main()
