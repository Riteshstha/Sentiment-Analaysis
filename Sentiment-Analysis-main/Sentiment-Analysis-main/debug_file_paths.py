#!/usr/bin/env python3

import sys
import os
from pathlib import Path

print("=== Debugging File Paths ===")

# Add src to path
sys.path.append('src')

# Check current working directory
print(f"Current working directory: {os.getcwd()}")

# Check if data files exist
data_files = [
    "src/data/emotions.txt",
    "src/data/ekman_mapping.json", 
    "src/data/sentiment_mapping.json"
]

for file_path in data_files:
    path = Path(file_path)
    print(f"{file_path}: {'✓ EXISTS' if path.exists() else '✗ NOT FOUND'}")
    if path.exists():
        print(f"  Size: {path.stat().st_size} bytes")

# Check model file
model_path = Path("src/models/best_model.pt")
print(f"src/models/best_model.pt: {'✓ EXISTS' if model_path.exists() else '✗ NOT FOUND'}")
if model_path.exists():
    print(f"  Size: {model_path.stat().st_size / (1024*1024):.1f} MB")

# Try importing EmotionAnalyzer
print("\n=== Testing Import ===")
try:
    from analysis.emotion_analyzer import EmotionAnalyzer
    print("✓ EmotionAnalyzer import successful")
    
    # Try initializing
    print("Attempting to initialize EmotionAnalyzer...")
    analyzer = EmotionAnalyzer()
    print("✓ EmotionAnalyzer initialized successfully")
    
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
