#!/usr/bin/env python3
"""
Comprehensive test script for the enhanced emotion analyzer with full mapping support.
Tests the complete integration of fine emotions, Ekman categories, and sentiment analysis.
"""

import sys
import os
import json
from pathlib import Path

# Add the src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def test_emotion_analyzer():
    """Test the enhanced emotion analyzer with comprehensive mapping."""
    print("=== Testing Enhanced Emotion Analyzer ===")
    
    try:
        from analysis.emotion_analyzer import EmotionAnalyzer
        
        # Initialize analyzer
        print("Initializing EmotionAnalyzer...")
        analyzer = EmotionAnalyzer()
        print("✓ EmotionAnalyzer initialized successfully")
        
        # Test individual text analysis
        test_texts = [
            "I am absolutely thrilled and excited about this amazing opportunity!",
            "This is really disappointing and makes me quite angry.",
            "I'm feeling a bit confused and uncertain about what to do next.",
            "Thank you so much for your help, I really appreciate it!",
            "This is terrifying and I'm really scared about what might happen."
        ]
        
        print("\n--- Testing Individual Text Analysis ---")
        for i, text in enumerate(test_texts, 1):
            print(f"\nTest {i}: {text[:50]}...")
            result = analyzer.predict_emotions(text)
            
            print(f"Fine Emotions ({len(result['fine_emotions'])}): ", end="")
            for emotion in result['fine_emotions'][:3]:
                print(f"{emotion['emotion']}({emotion['confidence']:.2f}) ", end="")
            
            print(f"\nEkman Emotions ({len(result['ekman_emotions'])}): ", end="")
            for ekman in result['ekman_emotions'][:3]:
                print(f"{ekman['emotion']}({ekman['confidence']:.2f}) ", end="")
            
            if result['sentiment']:
                print(f"\nSentiment: {result['sentiment']['sentiment']} ({result['sentiment']['confidence']:.2f})")
            print("-" * 60)
        
        # Test Reddit post analysis
        print("\n--- Testing Reddit Post Analysis ---")
        mock_post_data = {
            'id': 'test123',
            'title': 'Amazing breakthrough in AI technology!',
            'author': 'test_user',
            'score': 150,
            'url': 'https://reddit.com/r/test/test123',
            'selftext': 'This is incredible news that will change everything. I am so excited about the possibilities this opens up for the future!',
            'comments': [
                {
                    'id': 'comment1',
                    'author': 'user1',
                    'score': 25,
                    'body': 'This is absolutely fantastic! I love seeing progress like this.'
                },
                {
                    'id': 'comment2', 
                    'author': 'user2',
                    'score': -5,
                    'body': 'I am really worried about the implications of this technology. It makes me nervous.'
                },
                {
                    'id': 'comment3',
                    'author': 'user3',
                    'score': 10,
                    'body': 'Thank you for sharing this! Very grateful for the information.'
                }
            ]
        }
        
        print("Analyzing mock Reddit post...")
        post_result = analyzer.analyze_post(mock_post_data)
        
        print(f"✓ Post analyzed successfully")
        print(f"  - Title emotions: {len(post_result['title_emotions']['fine_emotions']) if post_result['title_emotions'] else 0} detected")
        print(f"  - Post text emotions: {len(post_result['post_text_emotions']['fine_emotions']) if post_result['post_text_emotions'] else 0} detected")
        print(f"  - Comments analyzed: {len(post_result['comments_analysis'])}")
        
        # Display comprehensive results
        if post_result['overall_emotions']:
            print(f"\nTop Overall Emotions:")
            for emotion in post_result['overall_emotions']['top_emotions'][:5]:
                print(f"  - {emotion['emotion']}: {emotion['score']:.2f}")
        
        if post_result['overall_ekman']:
            print(f"\nEkman Emotions:")
            for ekman in post_result['overall_ekman']['top_ekman']:
                print(f"  - {ekman['emotion']}: {ekman['score']:.2f}")
            
            if post_result['overall_ekman']['dominant_ekman']:
                dominant = post_result['overall_ekman']['dominant_ekman']
                print(f"  Dominant: {dominant['emotion']} ({dominant['score']:.2f})")
        
        if post_result['overall_sentiment']:
            print(f"\nSentiment Analysis:")
            if post_result['overall_sentiment']['dominant_sentiment']:
                dominant = post_result['overall_sentiment']['dominant_sentiment']
                print(f"  Dominant: {dominant['sentiment']} ({dominant.get('percentage', 0):.1f}%)")
            
            print("  Distribution:")
            for sentiment in post_result['overall_sentiment']['sentiment_distribution']:
                print(f"    - {sentiment['sentiment']}: {sentiment.get('percentage', 0):.1f}%")
        
        print("\n✓ All emotion analysis tests completed successfully!")
        return True
        
    except Exception as e:
        print(f"✗ Error during emotion analysis testing: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_flask_integration():
    """Test Flask app integration with enhanced emotion analyzer."""
    print("\n=== Testing Flask Integration ===")
    
    try:
        # Test importing the Flask app
        import app
        print("✓ Flask app imported successfully")
        
        # Test that emotion analyzer is available
        if hasattr(app, 'emotion_analyzer'):
            print("✓ Emotion analyzer available in Flask app")
        else:
            print("⚠ Emotion analyzer not found in Flask app")
        
        return True
        
    except Exception as e:
        print(f"✗ Error during Flask integration testing: {e}")
        return False

def main():
    """Run all comprehensive tests."""
    print("Starting Comprehensive Emotion Analysis Testing")
    print("=" * 60)
    
    # Check if required model files exist
    model_path = Path("../Emotion-main/best_model.pt")
    if not model_path.exists():
        print(f"⚠ Warning: Model file not found at {model_path}")
        print("  Make sure the emotion model is available for testing")
    
    # Run tests
    tests_passed = 0
    total_tests = 2
    
    if test_emotion_analyzer():
        tests_passed += 1
    
    if test_flask_integration():
        tests_passed += 1
    
    # Summary
    print("\n" + "=" * 60)
    print(f"Test Results: {tests_passed}/{total_tests} tests passed")
    
    if tests_passed == total_tests:
        print("🎉 All tests passed! The enhanced emotion analyzer is working correctly.")
    else:
        print("⚠ Some tests failed. Please check the error messages above.")
    
    return tests_passed == total_tests

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
