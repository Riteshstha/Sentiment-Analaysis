#!/usr/bin/env python3
"""
Quick test to diagnose issues and get the emotion system working.
"""

import sys
import os

# Add the src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def check_dependencies():
    """Check if required dependencies are available."""
    print("Checking dependencies...")
    
    missing = []
    
    try:
        import torch
        print(f"✓ PyTorch: {torch.__version__}")
    except ImportError:
        missing.append("torch")
        print("✗ PyTorch not found")
    
    try:
        import transformers
        print(f"✓ Transformers: {transformers.__version__}")
    except ImportError:
        missing.append("transformers")
        print("✗ Transformers not found")
    
    try:
        import flask
        print(f"✓ Flask: {flask.__version__}")
    except ImportError:
        missing.append("flask")
        print("✗ Flask not found")
    
    try:
        import sklearn
        print(f"✓ Scikit-learn: {sklearn.__version__}")
    except ImportError:
        missing.append("scikit-learn")
        print("✗ Scikit-learn not found")
    
    return missing

def test_basic_import():
    """Test basic imports without model loading."""
    print("\nTesting basic imports...")
    
    try:
        from analysis.emotion_analyzer import EmotionAnalyzer
        print("✓ EmotionAnalyzer class imported successfully")
        return True
    except Exception as e:
        print(f"✗ Failed to import EmotionAnalyzer: {e}")
        return False

def test_model_files():
    """Check if model files exist."""
    print("\nChecking model files...")
    
    from pathlib import Path
    
    # Check emotion model
    emotion_model_path = Path("../Emotion-main/best_model.pt")
    if emotion_model_path.exists():
        print(f"✓ Emotion model found: {emotion_model_path}")
    else:
        print(f"✗ Emotion model not found: {emotion_model_path}")
    
    # Check mapping files
    emotions_file = Path("../Emotion-main/data/emotions.txt")
    ekman_file = Path("../Emotion-main/data/ekman_mapping.json")
    sentiment_file = Path("../Emotion-main/data/sentiment_mapping.json")
    
    files_found = 0
    for file_path, name in [(emotions_file, "emotions.txt"), (ekman_file, "ekman_mapping.json"), (sentiment_file, "sentiment_mapping.json")]:
        if file_path.exists():
            print(f"✓ {name} found")
            files_found += 1
        else:
            print(f"✗ {name} not found: {file_path}")
    
    return files_found == 3

def main():
    """Run quick diagnostic tests."""
    print("=== Quick Diagnostic Test ===")
    
    # Check dependencies
    missing_deps = check_dependencies()
    if missing_deps:
        print(f"\n❌ Missing dependencies: {', '.join(missing_deps)}")
        print("Install them with: pip install " + " ".join(missing_deps))
        return False
    
    # Test imports
    if not test_basic_import():
        return False
    
    # Check model files
    if not test_model_files():
        print("\n⚠️ Some model files are missing, but we can still test the system")
    
    # Try to create analyzer instance (without loading model)
    try:
        print("\nTesting EmotionAnalyzer initialization...")
        from analysis.emotion_analyzer import EmotionAnalyzer
        
        # This might fail if model files are missing, but we can catch it
        analyzer = EmotionAnalyzer()
        print("✓ EmotionAnalyzer created successfully")
        
        # Test a simple prediction
        test_text = "I am happy and excited!"
        result = analyzer.predict_emotions(test_text)
        print(f"✓ Emotion prediction successful: {len(result.get('fine_emotions', []))} emotions detected")
        
        return True
        
    except Exception as e:
        print(f"✗ EmotionAnalyzer initialization failed: {e}")
        print("\nThis might be due to:")
        print("1. Missing model files")
        print("2. Incorrect file paths")
        print("3. Model compatibility issues")
        return False

if __name__ == "__main__":
    success = main()
    if success:
        print("\n🎉 Basic system is working! You can now run the Flask app.")
    else:
        print("\n❌ System has issues that need to be resolved.")
