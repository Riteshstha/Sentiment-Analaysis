#!/usr/bin/env python3
"""
Minimal test to check if the emotion system is working.
"""

import sys
import os
from pathlib import Path

# Add the src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def check_files():
    """Check if required files exist."""
    print("Checking required files...")
    
    model_file = Path("src/models/best_model.pt")
    if model_file.exists():
        print(f"✓ Model file found: {model_file}")
        print(f"  Size: {model_file.stat().st_size / (1024*1024):.1f} MB")
    else:
        print(f"✗ Model file not found: {model_file}")
        return False
    
    # Check mapping files
    mapping_files = [
        "C:/Users/Administrator/Desktop/reddit/Emotion-main/data/emotions.txt",
        "C:/Users/Administrator/Desktop/reddit/Emotion-main/data/ekman_mapping.json",
        "C:/Users/Administrator/Desktop/reddit/Emotion-main/data/sentiment_mapping.json"
    ]
    
    for file_path in mapping_files:
        if Path(file_path).exists():
            print(f"✓ {Path(file_path).name} found")
        else:
            print(f"✗ {Path(file_path).name} not found")
    
    return True

def test_imports():
    """Test basic imports."""
    print("\nTesting imports...")
    
    try:
        import torch
        print(f"✓ PyTorch: {torch.__version__}")
    except ImportError as e:
        print(f"✗ PyTorch import failed: {e}")
        return False
    
    try:
        from transformers import AutoTokenizer
        print("✓ Transformers imported")
    except ImportError as e:
        print(f"✗ Transformers import failed: {e}")
        return False
    
    try:
        from analysis.emotion_analyzer import EmotionAnalyzer
        print("✓ EmotionAnalyzer imported")
        return True
    except ImportError as e:
        print(f"✗ EmotionAnalyzer import failed: {e}")
        return False

def test_basic_functionality():
    """Test basic emotion analysis."""
    print("\nTesting basic functionality...")
    
    try:
        from analysis.emotion_analyzer import EmotionAnalyzer
        
        # Try to create analyzer
        print("Creating analyzer...")
        analyzer = EmotionAnalyzer()
        print("✓ Analyzer created successfully")
        
        # Test simple prediction
        print("Testing prediction...")
        text = "I am happy!"
        result = analyzer.predict_emotions(text)
        
        print(f"✓ Prediction successful")
        print(f"  Fine emotions: {len(result.get('fine_emotions', []))}")
        print(f"  Ekman emotions: {len(result.get('ekman_emotions', []))}")
        print(f"  Sentiment: {result.get('sentiment', {}).get('sentiment', 'None')}")
        
        # Show top results
        if result.get('fine_emotions'):
            top_emotion = result['fine_emotions'][0]
            print(f"  Top emotion: {top_emotion['emotion']} ({top_emotion['confidence']:.3f})")
        
        return True
        
    except Exception as e:
        print(f"✗ Basic functionality test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run minimal tests."""
    print("=== Minimal Emotion System Test ===")
    
    # Check files
    if not check_files():
        print("\n❌ Required files missing")
        return False
    
    # Test imports
    if not test_imports():
        print("\n❌ Import issues detected")
        return False
    
    # Test functionality
    if not test_basic_functionality():
        print("\n❌ Functionality test failed")
        return False
    
    print("\n🎉 All tests passed! The emotion system is working!")
    return True

if __name__ == "__main__":
    success = main()
    if not success:
        print("\n💡 Try installing missing dependencies with:")
        print("pip install torch transformers flask scikit-learn")
    
    input("\nPress Enter to continue...")
