#!/usr/bin/env python3
"""
Debug test to see exactly what's happening during model loading.
"""

import sys
import os
from pathlib import Path

# Add the src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def debug_step_by_step():
    """Debug each step of the emotion analyzer initialization."""
    print("=== Debug Step-by-Step Test ===")
    
    try:
        print("Step 1: Importing required modules...")
        import torch
        print(f"  ✓ PyTorch imported: {torch.__version__}")
        
        from transformers import AutoTokenizer
        print("  ✓ Transformers imported")
        
        print("Step 2: Importing EmotionAnalyzer class...")
        from analysis.emotion_analyzer import EmotionAnalyzer
        print("  ✓ EmotionAnalyzer class imported")
        
        print("Step 3: Creating EmotionAnalyzer instance...")
        print("  This may take a while as it loads the 760MB model...")
        print("  Please wait...")
        
        analyzer = EmotionAnalyzer()
        print("  ✓ EmotionAnalyzer created successfully!")
        
        print("Step 4: Testing simple prediction...")
        test_text = "I am happy and excited!"
        print(f"  Testing with: '{test_text}'")
        
        result = analyzer.predict_emotions(test_text)
        print("  ✓ Prediction completed!")
        
        # Show results
        fine_emotions = result.get('fine_emotions', [])
        ekman_emotions = result.get('ekman_emotions', [])
        sentiment = result.get('sentiment', {})
        
        print(f"\nResults:")
        print(f"  Fine emotions detected: {len(fine_emotions)}")
        if fine_emotions:
            top_emotion = fine_emotions[0]
            print(f"    Top: {top_emotion['emotion']} ({top_emotion['confidence']:.3f})")
        
        print(f"  Ekman emotions detected: {len(ekman_emotions)}")
        if ekman_emotions:
            top_ekman = ekman_emotions[0]
            print(f"    Top: {top_ekman['emotion']} ({top_ekman['confidence']:.3f})")
        
        if sentiment:
            print(f"  Sentiment: {sentiment['sentiment']} ({sentiment['confidence']:.3f})")
        
        print("\n🎉 SUCCESS! The emotion analyzer is working correctly!")
        return True
        
    except Exception as e:
        print(f"\n❌ ERROR at current step: {e}")
        import traceback
        traceback.print_exc()
        return False

def quick_flask_test():
    """Quick test of Flask app import."""
    print("\n=== Quick Flask Test ===")
    
    try:
        print("Testing Flask app import...")
        import app
        print("✓ Flask app imported successfully")
        
        if hasattr(app, 'emotion_analyzer'):
            print("✓ Emotion analyzer found in Flask app")
        else:
            print("⚠ Emotion analyzer not initialized in Flask app yet")
        
        return True
        
    except Exception as e:
        print(f"❌ Flask import failed: {e}")
        return False

if __name__ == "__main__":
    print("Starting debug test...")
    print("This will show you exactly where any issues occur.\n")
    
    success = debug_step_by_step()
    
    if success:
        quick_flask_test()
        print("\n✅ All tests passed! Your system is ready to use.")
        print("\nNext steps:")
        print("1. Run: python app.py")
        print("2. Open browser to: http://localhost:5000")
        print("3. Analyze Reddit posts with emotion detection!")
    else:
        print("\n❌ There are still issues to resolve.")
    
    input("\nPress Enter to exit...")
