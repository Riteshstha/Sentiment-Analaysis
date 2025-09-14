#!/usr/bin/env python3
"""
Cached version of EmotionAnalyzer that loads the model once and reuses it.
"""

import os
import json
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from typing import Dict, List, Any
from collections import defaultdict
from pathlib import Path

# Global cache for the loaded model
_cached_analyzer = None

def clear_cache():
    """Clear the cached analyzer to force reload."""
    global _cached_analyzer
    _cached_analyzer = None
    print("🔄 Emotion analyzer cache cleared")

class CachedEmotionAnalyzer:
    """Cached emotion analyzer that loads model once and reuses it."""
    
    @classmethod
    def get_instance(cls):
        """Get singleton instance of the emotion analyzer."""
        global _cached_analyzer
        if _cached_analyzer is None:
            _cached_analyzer = cls()
        return _cached_analyzer
    
    def __init__(self):
        """Initialize the cached emotion analyzer."""
        print("Loading emotion model for the first time (this may take 1-2 minutes)...")
        from .emotion_analyzer import EmotionAnalyzer
        self.analyzer = EmotionAnalyzer()
        print("✓ Emotion model loaded and cached successfully!")
    
    def predict_emotions(self, text: str) -> Dict[str, Any]:
        """Predict emotions for the given text."""
        return self.analyzer.predict_emotions(text)
    
    def analyze_post(self, post_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze emotions in a Reddit post and its comments."""
        return self.analyzer.analyze_post(post_data)

# Convenience function
def get_emotion_analyzer():
    """Get the cached emotion analyzer instance."""
    return CachedEmotionAnalyzer.get_instance()
