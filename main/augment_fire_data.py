import os
import random
import numpy as np
from PIL import Image, ImageEnhance

# Configuration
TARGET_DIR = "dataset_spectrograms/2_Fire"
TARGET_COUNT = 100

def add_gaussian_noise(image, mean=0, std=10):
    """
    Add random Gaussian noise to the image.
    Standard deviation determines noise intensity.
    """
    # Convert image to numpy array
    img_array = np.array(image).astype(float)
    
    # Generate noise
    noise = np.random.normal(mean, std, img_array.shape)
    
    # Add noise
    noisy_img_array = img_array + noise
    
    # Clip values to valid range [0, 255]
    noisy_img_array = np.clip(noisy_img_array, 0, 255).astype(np.uint8)
    
    # Convert back to PIL Image
    return Image.fromarray(noisy_img_array)

def adjust_brightness(image, min_factor=0.85, max_factor=1.15):
    """
    Randomly adjust image brightness within a specified range.
    Factor 1.0 is original brightness.
    """
    enhancer = ImageEnhance.Brightness(image)
    factor = random.uniform(min_factor, max_factor)
    return enhancer.enhance(factor)

def augment_data():
    print(f"=== Starting Data Augmentation for {TARGET_DIR} ===")
    
    if not os.path.exists(TARGET_DIR):
        print(f"Error: Directory {TARGET_DIR} not found.")
        return

    # Get list of existing images (original source images)
    existing_files = [f for f in os.listdir(TARGET_DIR) if f.lower().endswith('.png')]
    current_count = len(existing_files)
    
    print(f"Current Count: {current_count}")
    print(f"Target Count: {TARGET_COUNT}")
    
    if current_count >= TARGET_COUNT:
        print("Target count already met. No augmentation needed.")
        return

    needed_count = TARGET_COUNT - current_count
    print(f"Generating {needed_count} new augmented images...")
    
    generated_count = 0
    
    while generated_count < needed_count:
        # Pick a random source image
        source_filename = random.choice(existing_files)
        source_path = os.path.join(TARGET_DIR, source_filename)
        
        try:
            with Image.open(source_path) as img:
                # Ensure we work on a copy to avoid locking issues (though PIL loads to memory usually)
                aug_img = img.copy()
                
                # Apply Augmentations
                # 1. Brightness
                aug_img = adjust_brightness(aug_img)
                
                # 2. Gaussian Noise
                aug_img = add_gaussian_noise(aug_img)
                
                # Save augmented image
                # Naming: aug_fire_1.png, aug_fire_2.png, etc.
                new_filename = f"aug_fire_{generated_count + 1}.png"
                save_path = os.path.join(TARGET_DIR, new_filename)
                
                aug_img.save(save_path)
                print(f"  [Generated] {new_filename} (Source: {source_filename})")
                
                generated_count += 1
                
        except Exception as e:
            print(f"  [Error] Failed to augment {source_filename}: {e}")

    print("=== Augmentation Complete ===")
    
    # Final Verification
    final_files = [f for f in os.listdir(TARGET_DIR) if f.lower().endswith('.png')]
    print(f"Final Count in {TARGET_DIR}: {len(final_files)}")

if __name__ == "__main__":
    augment_data()
