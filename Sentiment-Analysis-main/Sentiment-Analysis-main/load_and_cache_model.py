#!/usr/bin/env python3
"""
Load and cache the emotion model for faster subsequent use.
"""

import sys
import os
import time

# Add the src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

print("=== Loading Emotion Model to Cache ===")
print("This will load the 760MB model once and keep it ready...")

start_time = time.time()

try:
    print("Importing EmotionAnalyzer...")
    from analysis.emotion_analyzer import EmotionAnalyzer
    
    print("Loading model (this may take 1-2 minutes)...")
    analyzer = EmotionAnalyzer()
    
    load_time = time.time() - start_time
    print(f"✓ Model loaded in {load_time:.1f} seconds!")
    
    # Test the model
    print("Testing model...")
    result = analyzer.predict_emotions("I am happy!")
    
    print("✓ Model test successful!")
    print(f"  Detected {len(result.get('fine_emotions', []))} fine emotions")
    print(f"  Detected {len(result.get('ekman_emotions', []))} Ekman emotions")
    
    # Save reference globally for reuse
    import sys
    sys.modules[__name__].cached_analyzer = analyzer
    
    print("\n🎉 Model is now cached and ready!")
    print("You can now run Flask app or tests quickly.")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()

print("\nModel loading complete. You can now use the system.")
input("Press Enter to continue...")
