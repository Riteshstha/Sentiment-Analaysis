#!/usr/bin/env python3
"""
Test script to verify the emotion analyzer integration works correctly.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.analysis.emotion_analyzer import EmotionAnalyzer

def test_emotion_analyzer():
    """Test the emotion analyzer with sample text."""
    print("Testing Emotion Analyzer Integration...")
    
    try:
        # Initialize the emotion analyzer
        print("1. Loading emotion analyzer...")
        analyzer = EmotionAnalyzer()
        print("   ✓ Emotion analyzer loaded successfully!")
        
        # Test with sample text
        sample_texts = [
            "I'm so excited about this new project! It's going to be amazing!",
            "I'm really disappointed with the results. This is frustrating.",
            "The weather is nice today. Nothing special happening.",
            "I love spending time with my family. They make me so happy!",
            "I'm confused about what to do next. This is really puzzling."
        ]
        
        print("\n2. Testing emotion prediction on sample texts...")
        for i, text in enumerate(sample_texts, 1):
            print(f"\n   Test {i}: '{text[:50]}...'")
            
            try:
                result = analyzer.predict_emotions(text)
                
                print(f"   Fine emotions: {len(result['fine_emotions'])} detected")
                for emotion in result['fine_emotions'][:3]:
                    print(f"     - {emotion['emotion']}: {emotion['confidence']:.3f}")
                
                print(f"   Sentiment: {result['sentiment']['sentiment']} ({result['sentiment']['confidence']:.3f})")
                
            except Exception as e:
                print(f"   ✗ Error in prediction: {str(e)}")
                return False
        
        print("\n3. Testing post analysis...")
        sample_post = {
            'id': 'test123',
            'title': 'Amazing breakthrough in AI research!',
            'author': 'test_user',
            'score': 100,
            'url': 'https://reddit.com/test',
            'selftext': 'Scientists have made an incredible discovery that will change everything!',
            'comments': [
                {
                    'id': 'c1',
                    'author': 'user1',
                    'body': 'This is fantastic news! I can\'t wait to see what happens next.',
                    'score': 50
                },
                {
                    'id': 'c2', 
                    'author': 'user2',
                    'body': 'I\'m skeptical about this. Seems too good to be true.',
                    'score': 20
                }
            ]
        }
        
        try:
            post_analysis = analyzer.analyze_post(sample_post)
            print("   ✓ Post analysis completed successfully!")
            
            if post_analysis['title_emotions']:
                print(f"   Title emotions: {len(post_analysis['title_emotions']['fine_emotions'])} detected")
            
            if post_analysis['overall_emotions']:
                print(f"   Overall emotions: {len(post_analysis['overall_emotions']['top_emotions'])} detected")
                print(f"   Total analyzed: {post_analysis['overall_emotions']['total_analyzed']}")
            
        except Exception as e:
            print(f"   ✗ Error in post analysis: {str(e)}")
            return False
        
        print("\n✓ All tests passed! Emotion analyzer is working correctly.")
        return True
        
    except Exception as e:
        print(f"✗ Failed to initialize emotion analyzer: {str(e)}")
        print("\nPossible issues:")
        print("- Model file not found at expected path")
        print("- Missing dependencies (torch, transformers)")
        print("- GPU/CUDA issues")
        return False

def test_app_integration():
    """Test that the Flask app can import everything correctly."""
    print("\nTesting Flask App Integration...")
    
    try:
        # Test imports
        from src.analysis.sentiment_analyzer import SentimentAnalyzer
        from src.analysis.emotion_analyzer import EmotionAnalyzer
        from src.data.reddit_client import RedditClient
        
        print("✓ All imports successful!")
        
        # Test initialization (without actually loading models)
        print("✓ App integration test passed!")
        return True
        
    except ImportError as e:
        print(f"✗ Import error: {str(e)}")
        return False
    except Exception as e:
        print(f"✗ Integration error: {str(e)}")
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("EMOTION ANALYZER INTEGRATION TEST")
    print("=" * 60)
    
    # Test emotion analyzer
    emotion_test = test_emotion_analyzer()
    
    # Test app integration
    app_test = test_app_integration()
    
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    print(f"Emotion Analyzer: {'✓ PASS' if emotion_test else '✗ FAIL'}")
    print(f"App Integration:  {'✓ PASS' if app_test else '✗ FAIL'}")
    
    if emotion_test and app_test:
        print("\n🎉 All tests passed! The system is ready to use.")
        print("\nTo run the Flask app:")
        print("1. cd to the Sentiment-Analysis-main directory")
        print("2. Install requirements: pip install -r requirements.txt")
        print("3. Run: python app.py")
        print("4. Open http://localhost:8000 in your browser")
    else:
        print("\n❌ Some tests failed. Please check the errors above.")
    
    sys.exit(0 if (emotion_test and app_test) else 1)
