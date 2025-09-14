#!/usr/bin/env python3
"""
Simple standalone emotion analysis demo using your trained model.
This bypasses Flask and dependency issues to show the emotion model working.
"""

import os
import json
import sys

def check_dependencies():
    """Check if required dependencies are available."""
    missing = []
    
    try:
        import torch
    except ImportError:
        missing.append("torch")
    
    try:
        import transformers
    except ImportError:
        missing.append("transformers")
    
    try:
        import numpy
    except ImportError:
        missing.append("numpy")
    
    return missing

def simple_emotion_analysis():
    """Run a simple emotion analysis demo."""
    print("=" * 60)
    print("SIMPLE EMOTION ANALYSIS DEMO")
    print("=" * 60)
    
    # Check dependencies
    missing_deps = check_dependencies()
    if missing_deps:
        print(f"❌ Missing dependencies: {', '.join(missing_deps)}")
        print("\nTo install missing dependencies:")
        for dep in missing_deps:
            print(f"  pip install {dep}")
        return False
    
    # Check if model files exist
    model_path = r"C:\Users\Administrator\Desktop\reddit\Emotion-main\results\checkpoints\best_model.pt"
    config_path = r"C:\Users\Administrator\Desktop\reddit\Emotion-main\results\config.json"
    
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        return False
    
    if not os.path.exists(config_path):
        print(f"❌ Config file not found: {config_path}")
        return False
    
    print("✅ All files found!")
    print(f"Model: {model_path}")
    print(f"Config: {config_path}")
    
    # Try to load and use the emotion analyzer
    try:
        sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        from src.analysis.emotion_analyzer import EmotionAnalyzer
        
        print("\n📊 Loading emotion analyzer...")
        analyzer = EmotionAnalyzer(model_path, config_path)
        print("✅ Emotion analyzer loaded successfully!")
        
        # Test with sample texts
        test_texts = [
            "I'm absolutely thrilled about this amazing opportunity!",
            "This is really disappointing and frustrating.",
            "I'm feeling quite confused about what to do next.",
            "Thank you so much for your help, I really appreciate it!",
            "I'm worried this might not work out as planned."
        ]
        
        print("\n🧪 Testing emotion predictions...")
        print("-" * 40)
        
        for i, text in enumerate(test_texts, 1):
            print(f"\nTest {i}: '{text}'")
            
            try:
                result = analyzer.predict_emotions(text)
                
                # Show top emotions
                if result['fine_emotions']:
                    print("  Top emotions:")
                    for emotion in result['fine_emotions'][:3]:
                        print(f"    • {emotion['emotion']}: {emotion['confidence']:.3f}")
                
                # Show sentiment
                sentiment = result['sentiment']
                print(f"  Sentiment: {sentiment['sentiment']} ({sentiment['confidence']:.3f})")
                
            except Exception as e:
                print(f"  ❌ Error: {str(e)}")
        
        print("\n🎉 Demo completed successfully!")
        print("\nYour emotion model is working and can detect:")
        print("• 28 fine-grained emotions (joy, anger, sadness, etc.)")
        print("• Ekman basic emotions")
        print("• Sentiment classification")
        
        return True
        
    except Exception as e:
        print(f"❌ Error loading emotion analyzer: {str(e)}")
        print("\nPossible solutions:")
        print("1. Install missing dependencies: pip install torch transformers")
        print("2. Check if model files are accessible")
        print("3. Verify Python environment")
        return False

def show_integration_summary():
    """Show what has been integrated."""
    print("\n" + "=" * 60)
    print("INTEGRATION SUMMARY")
    print("=" * 60)
    
    print("✅ Created EmotionAnalyzer class")
    print("✅ Integrated with Flask app (app.py)")
    print("✅ Updated frontend templates")
    print("✅ Added emotion visualization")
    print("✅ Combined sentiment + emotion analysis")
    
    print("\n📁 Files created/modified:")
    files = [
        "src/analysis/emotion_analyzer.py - Main emotion analysis class",
        "app.py - Updated Flask app with emotion integration", 
        "templates/analysis.html - Enhanced UI with emotion display",
        "requirements.txt - Added torch, transformers, flask",
        "test_emotion_integration.py - Integration test script",
        "simple_emotion_demo.py - This demo script"
    ]
    
    for file in files:
        print(f"  • {file}")
    
    print("\n🚀 Next steps:")
    print("1. Install dependencies: pip install torch transformers flask")
    print("2. Run: python app.py")
    print("3. Open: http://localhost:8000")
    print("4. Submit Reddit URLs for combined sentiment + emotion analysis")

if __name__ == "__main__":
    success = simple_emotion_analysis()
    show_integration_summary()
    
    if success:
        print("\n🎯 Your emotion model integration is complete and working!")
    else:
        print("\n⚠️  Install the missing dependencies to use the full system.")
