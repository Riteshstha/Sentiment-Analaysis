#!/usr/bin/env python3
"""
Pre-load the emotion model to cache for faster subsequent use.
This script loads the model once and keeps it in memory.
"""

import sys
import os
from pathlib import Path
import time

# Add the src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def preload_model():
    """Pre-load the emotion model and cache it."""
    print("=== Pre-loading Emotion Model ===")
    print("Loading 760MB model - this may take 1-2 minutes...")
    
    start_time = time.time()
    
    try:
        print("Step 1: Importing modules...")
        from analysis.emotion_analyzer import EmotionAnalyzer
        
        print("Step 2: Loading model (please wait)...")
        analyzer = EmotionAnalyzer()
        
        load_time = time.time() - start_time
        print(f"✓ Model loaded successfully in {load_time:.1f} seconds!")
        
        print("Step 3: Testing model with sample text...")
        test_result = analyzer.predict_emotions("I am happy and excited!")
        
        print(f"✓ Model test successful!")
        print(f"  - Fine emotions: {len(test_result.get('fine_emotions', []))}")
        print(f"  - Ekman emotions: {len(test_result.get('ekman_emotions', []))}")
        print(f"  - Sentiment: {test_result.get('sentiment', {}).get('sentiment', 'None')}")
        
        print("\n🎉 Model is now cached and ready for fast use!")
        print("\nThe model will remain in memory for this session.")
        print("You can now run your Flask app or other tests quickly.")
        
        # Keep the model in memory
        print("\nKeeping model in memory... Press Ctrl+C to exit when done.")
        
        # Global reference to keep model loaded
        global cached_analyzer
        cached_analyzer = analyzer
        
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n\nModel cache session ended.")
            
        return analyzer
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    preload_model()
