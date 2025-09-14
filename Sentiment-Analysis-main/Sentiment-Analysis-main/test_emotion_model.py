#!/usr/bin/env python3
"""
Direct test of the emotion analysis model to verify correct probability normalization
"""

import torch
import numpy as np
from src.analysis.emotion_analyzer import EmotionAnalyzer
import json

def test_emotion_model():
    print("🧪 Testing Emotion Model Directly...")
    
    # Initialize the emotion analyzer
    try:
        analyzer = EmotionAnalyzer()
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return
    
    # Test texts
    test_texts = [
        "Modi : What should we do about Nepal claiming lipulek? Xi : Don't worry about it. They are irrelevant. Putin : Who is Nepal?",
        "Trump claiming peace prize for uniting them.",
        "I love this amazing post! It's so exciting and wonderful!",
        "This is terrible and makes me very angry and sad.",
        "I'm not sure what to think about this situation."
    ]
    
    print("\n" + "="*80)
    
    for i, text in enumerate(test_texts, 1):
        print(f"\n🔍 Test {i}: {text[:60]}...")
        
        try:
            # Analyze the text
            result = analyzer.analyze_text(text)
            
            # Check fine-grained emotions
            print(f"\n📊 Fine-Grained Emotions:")
            emotions = result.get('fine_emotions', [])
            total_confidence = sum(e['confidence'] for e in emotions)
            print(f"   Total confidence sum: {total_confidence:.4f}")
            
            # Show top 5 emotions
            for j, emotion in enumerate(emotions[:5]):
                percentage = emotion['confidence'] * 100
                print(f"   {j+1}. {emotion['emotion']}: {percentage:.1f}%")
            
            # Check if any emotion exceeds 100%
            max_emotion = max(emotions, key=lambda x: x['confidence']) if emotions else None
            if max_emotion and max_emotion['confidence'] > 1.0:
                print(f"   ⚠️  WARNING: {max_emotion['emotion']} exceeds 100%: {max_emotion['confidence']*100:.1f}%")
            
            # Check sentiment
            sentiment = result.get('sentiment', {})
            print(f"\n💭 Sentiment: {sentiment.get('sentiment', 'N/A')} ({sentiment.get('confidence', 0)*100:.1f}%)")
            
            # Check distribution
            distribution = sentiment.get('distribution', {})
            dist_sum = sum(distribution.values())
            print(f"   Distribution sum: {dist_sum:.4f}")
            for sent, prob in distribution.items():
                print(f"   {sent}: {prob*100:.1f}%")
                
        except Exception as e:
            print(f"   ❌ Error analyzing text: {e}")
        
        print("-" * 60)
    
    print("\n🔬 Raw Model Output Test...")
    
    # Test raw model output
    try:
        # Use the first test text
        text = test_texts[0]
        
        # Tokenize
        inputs = analyzer.tokenizer(
            text,
            return_tensors='pt',
            truncation=True,
            padding=True,
            max_length=512
        )
        
        # Get raw model outputs
        with torch.no_grad():
            emo_logits, ekm_logits, snt_logits = analyzer.model(
                inputs['input_ids'], 
                inputs['attention_mask']
            )
            
            # Convert to probabilities
            emo_probs = torch.sigmoid(emo_logits).cpu().numpy()[0]
            
            print(f"Raw sigmoid outputs (first 10):")
            for i in range(min(10, len(emo_probs))):
                emotion = analyzer.emotions[i] if i < len(analyzer.emotions) else f"emotion_{i}"
                print(f"   {emotion}: {emo_probs[i]:.6f}")
            
            print(f"\nRaw probabilities sum: {np.sum(emo_probs):.6f}")
            print(f"Max probability: {np.max(emo_probs):.6f}")
            print(f"Min probability: {np.min(emo_probs):.6f}")
            
            # Test normalization
            emo_probs_clipped = np.clip(emo_probs, 0, 1)
            emo_sum = np.sum(emo_probs_clipped)
            emo_probs_normalized = emo_probs_clipped / emo_sum if emo_sum > 0 else emo_probs_clipped
            
            print(f"\nAfter clipping and normalization:")
            print(f"   Sum: {np.sum(emo_probs_normalized):.6f}")
            print(f"   Max: {np.max(emo_probs_normalized):.6f}")
            print(f"   Top 5 normalized:")
            
            # Get top 5
            top_indices = np.argsort(emo_probs_normalized)[-5:][::-1]
            for idx in top_indices:
                emotion = analyzer.emotions[idx] if idx < len(analyzer.emotions) else f"emotion_{idx}"
                print(f"     {emotion}: {emo_probs_normalized[idx]*100:.2f}%")
                
    except Exception as e:
        print(f"❌ Error in raw model test: {e}")
    
    print("\n" + "="*80)
    print("✅ Model testing complete!")

if __name__ == "__main__":
    test_emotion_model()
