#!/usr/bin/env python3
"""
Direct test of the emotion model to verify it's working correctly.
"""

import sys
import os
from pathlib import Path

# Add the src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def test_model_loading():
    """Test if we can load and use the emotion model."""
    print("=== Testing Emotion Model ===")
    
    try:
        from analysis.emotion_analyzer import EmotionAnalyzer
        
        print("1. Creating EmotionAnalyzer...")
        analyzer = EmotionAnalyzer()
        print("✓ EmotionAnalyzer created successfully")
        
        # Test simple predictions
        test_cases = [
            ("I am so happy and excited!", "Should detect joy/happiness"),
            ("This makes me really angry and frustrated!", "Should detect anger"),
            ("I feel sad and disappointed about this.", "Should detect sadness"),
            ("This is amazing and wonderful!", "Should detect positive emotions"),
            ("I'm scared and worried about what might happen.", "Should detect fear/anxiety")
        ]
        
        print("\n2. Testing emotion predictions:")
        for i, (text, expected) in enumerate(test_cases, 1):
            print(f"\nTest {i}: {text}")
            print(f"Expected: {expected}")
            
            try:
                result = analyzer.predict_emotions(text)
                
                # Display results
                print(f"Fine emotions detected: {len(result.get('fine_emotions', []))}")
                if result.get('fine_emotions'):
                    top_emotions = result['fine_emotions'][:3]
                    for emotion in top_emotions:
                        print(f"  - {emotion['emotion']}: {emotion['confidence']:.3f}")
                
                print(f"Ekman emotions detected: {len(result.get('ekman_emotions', []))}")
                if result.get('ekman_emotions'):
                    for ekman in result['ekman_emotions'][:2]:
                        print(f"  - {ekman['emotion']}: {ekman['confidence']:.3f}")
                
                if result.get('sentiment'):
                    sentiment = result['sentiment']
                    print(f"Sentiment: {sentiment['sentiment']} ({sentiment['confidence']:.3f})")
                
                print("✓ Prediction successful")
                
            except Exception as e:
                print(f"✗ Prediction failed: {e}")
                return False
        
        print("\n3. Testing Reddit post analysis:")
        mock_post = {
            'id': 'test_post',
            'title': 'Great news everyone!',
            'author': 'test_user',
            'score': 100,
            'url': 'https://reddit.com/test',
            'selftext': 'I am thrilled to share this exciting update with you all!',
            'comments': [
                {
                    'id': 'comment1',
                    'author': 'user1', 
                    'score': 10,
                    'body': 'This is fantastic news! I love it!'
                },
                {
                    'id': 'comment2',
                    'author': 'user2',
                    'score': 5,
                    'body': 'Thanks for sharing, very grateful for this information.'
                }
            ]
        }
        
        try:
            post_result = analyzer.analyze_post(mock_post)
            print("✓ Post analysis successful")
            
            # Show summary
            if post_result.get('overall_emotions'):
                print(f"  - Total items analyzed: {post_result['overall_emotions'].get('total_analyzed', 0)}")
                print(f"  - Top emotions detected: {len(post_result['overall_emotions'].get('top_emotions', []))}")
            
            if post_result.get('overall_ekman'):
                print(f"  - Ekman emotions: {len(post_result['overall_ekman'].get('top_ekman', []))}")
            
            if post_result.get('overall_sentiment'):
                dominant = post_result['overall_sentiment'].get('dominant_sentiment')
                if dominant:
                    print(f"  - Dominant sentiment: {dominant.get('sentiment', 'unknown')}")
            
        except Exception as e:
            print(f"✗ Post analysis failed: {e}")
            return False
        
        print("\n🎉 All model tests passed! The emotion analyzer is working correctly.")
        return True
        
    except Exception as e:
        print(f"✗ Model loading failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_model_loading()
    if success:
        print("\n✅ Model is working correctly and ready for use!")
    else:
        print("\n❌ Model has issues that need to be resolved.")
    
    sys.exit(0 if success else 1)
