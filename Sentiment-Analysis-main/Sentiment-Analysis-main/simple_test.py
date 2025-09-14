#!/usr/bin/env python3

import sys
import traceback
sys.path.append('src')

try:
    print("Testing EmotionAnalyzer initialization...")
    from analysis.emotion_analyzer import EmotionAnalyzer
    print("✓ Import successful")
    
    analyzer = EmotionAnalyzer()
    print("✓ EmotionAnalyzer initialized successfully")
    
    # Test a simple prediction
    result = analyzer.predict_emotions("I am very happy today!")
    print("✓ Prediction successful")
    print(f"Sample result keys: {list(result.keys())}")
    
except Exception as e:
    print(f"✗ Error: {e}")
    traceback.print_exc()
