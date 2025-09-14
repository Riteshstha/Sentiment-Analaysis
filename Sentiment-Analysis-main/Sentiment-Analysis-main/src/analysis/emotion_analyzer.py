import os
import json
import torch
import torch.nn as nn
import numpy as np
from transformers import AutoTokenizer, AutoModel
from typing import Dict, List, Any
from collections import defaultdict
from pathlib import Path

class HierarchicalEmotionClassifier(torch.nn.Module):
    """Hierarchical emotion classifier model architecture."""
    
    def __init__(self, model_name, num_emotions, num_ekman, num_sentiments=3):
        super().__init__()
        from transformers import AutoModel
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden_size = self.backbone.config.hidden_size
        
        self.emotion_classifier = torch.nn.Linear(hidden_size, num_emotions)
        self.ekman_classifier = torch.nn.Linear(hidden_size, num_ekman)
        self.sentiment_classifier = torch.nn.Linear(hidden_size, num_sentiments)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        if getattr(outputs, "pooler_output", None) is not None:
            pooled = outputs.pooler_output
        else:
            pooled = outputs.last_hidden_state[:, 0, :]
        
        emo_logits = self.emotion_classifier(pooled)
        ekm_logits = self.ekman_classifier(pooled)
        snt_logits = self.sentiment_classifier(pooled)
        return emo_logits, ekm_logits, snt_logits


class EmotionAnalyzer:
    """Analyze emotions in text using the trained hierarchical emotion model."""
    
    def __init__(self):
        """Initialize the emotion analyzer with robust error handling."""
        try:
            # Force CPU usage to avoid CUDA memory issues
            self.device = torch.device('cpu')
            print(f"Using device: {self.device}")
            
            # Load configuration - match actual trained model dimensions
            self.config = {
                'model_name': 'distilbert-base-uncased',  # Actual model used in training (768-dim embeddings)
                'num_emotions': 28,
                'num_ekman': 27,  # Model was trained with 27 Ekman classes, not 6
                'num_sentiments': 3,
                'threshold': 0.15,  # Lowered threshold for more sensitive detection
                'max_length': 256,  # Increased for longer Reddit comments
                'min_confidence': 0.4  # Higher minimum for final predictions
            }
            
            print("Configuration loaded successfully")
        except Exception as e:
            print(f"Error in initial setup: {e}")
            raise
        
        # Set up paths first - check multiple possible locations
        possible_paths = [
            Path(__file__).parent.parent / "models" / "best_model.pt",  # Local models directory
            Path(__file__).parent.parent.parent.parent / "Emotion-main" / "best_model.pt",  # Original location
        ]
        
        self.model_path = None
        for path in possible_paths:
            if path.exists():
                self.model_path = path
                break
        
        if not self.model_path:
            print(f"Model file not found in any of these locations: {possible_paths}")
            raise FileNotFoundError(f"Model file not found in any of these locations: {possible_paths}")
        
        print(f"Found model at: {self.model_path}")
        self.base_path = self.model_path.parent
        
        try:
            # Load emotions and mappings (now that base_path is set)
            print("Loading emotions and mappings...")
            self.emotions = self._load_emotions()
            self.ekman_mapping = self._load_ekman_mapping()
            self.sentiment_mapping = self._load_sentiment_mapping()
            
            # Create reverse mappings
            self.ekman_emotions = sorted(list(self.ekman_mapping.keys()))
            self.sentiments = ['positive', 'negative', 'ambiguous']
            
            # Create emotion emoji mapping
            self.emotion_emojis = {
                'joy': '😊', 'anger': '😠', 'sadness': '😢', 'fear': '😨', 'surprise': '😮',
                'love': '❤️', 'excitement': '🎉', 'gratitude': '🙏', 'curiosity': '🤔',
                'confusion': '😕', 'disappointment': '😞', 'approval': '👍', 'disapproval': '👎',
                'amusement': '😄', 'admiration': '🌟', 'optimism': '☀️', 'nervousness': '😰',
                'embarrassment': '😳', 'pride': '😤', 'relief': '😌', 'grief': '😭',
                'remorse': '😔', 'disgust': '🤢', 'desire': '😍', 'caring': '🤗',
                'annoyance': '😤', 'realization': '💡'
            }
            print("Mappings loaded successfully")
            
            # Load tokenizer with error handling
            print("Loading tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.config['model_name'])
            print("Tokenizer loaded successfully")
            
            # Load model with memory-safe approach
            print("Loading emotion model...")
            self.model = self._load_model_safe(self.model_path)
            if self.model:
                self.model.eval()
                print("Model loaded and set to evaluation mode")
            else:
                raise RuntimeError("Failed to load model")
                
        except Exception as e:
            print(f"Error during initialization: {e}")
            print(f"Error type: {type(e).__name__}")
            import traceback
            traceback.print_exc()
            raise
    
    def _load_emotions(self) -> List[str]:
        """Load emotion labels."""
        # Try multiple locations for emotions.txt
        possible_emotions_paths = [
            Path(__file__).parent.parent / "data" / "emotions.txt",  # Local data directory
            self.base_path / "emotions.txt",  # Same directory as model
            Path("C:/Users/Administrator/Desktop/reddit/Emotion-main/data/emotions.txt"),  # Original location
        ]
        
        for emotions_path in possible_emotions_paths:
            if emotions_path.exists():
                with open(emotions_path, 'r') as f:
                    return [line.strip() for line in f.readlines()]
        
        raise FileNotFoundError(f"emotions.txt not found in any of these locations: {possible_emotions_paths}")
    
    def _load_ekman_mapping(self) -> Dict[str, List[str]]:
        """Load Ekman emotion mapping."""
        # Try multiple locations for ekman_mapping.json
        possible_mapping_paths = [
            Path(__file__).parent.parent / "data" / "ekman_mapping.json",  # Local data directory
            Path("C:/Users/Administrator/Desktop/reddit/Emotion-main/data/ekman_mapping.json"),  # Original location
        ]
        
        for mapping_path in possible_mapping_paths:
            if mapping_path.exists():
                with open(mapping_path, 'r') as f:
                    return json.load(f)
        
        raise FileNotFoundError(f"ekman_mapping.json not found in any of these locations: {possible_mapping_paths}")
    
    def _load_sentiment_mapping(self) -> Dict[str, List[str]]:
        """Load sentiment mapping."""
        # Try multiple locations for sentiment_mapping.json
        possible_mapping_paths = [
            Path(__file__).parent.parent / "data" / "sentiment_mapping.json",  # Local data directory
            Path("C:/Users/Administrator/Desktop/reddit/Emotion-main/data/sentiment_mapping.json"),  # Original location
        ]
        
        for mapping_path in possible_mapping_paths:
            if mapping_path.exists():
                with open(mapping_path, 'r') as f:
                    return json.load(f)
        
        raise FileNotFoundError(f"sentiment_mapping.json not found in any of these locations: {possible_mapping_paths}")
    
    def _load_model_safe(self, model_path: str) -> HierarchicalEmotionClassifier:
        """Load the trained model with memory-safe approach and error handling."""
        try:
            print(f"Creating model architecture...")
            model = HierarchicalEmotionClassifier(
                model_name=self.config['model_name'],
                num_emotions=self.config['num_emotions'],
                num_ekman=self.config['num_ekman'],
                num_sentiments=self.config['num_sentiments']
            )
            
            print(f"Moving model to device: {self.device}")
            model = model.to(self.device)
            
            print(f"Loading checkpoint from: {model_path}")
            print(f"Model file size: {model_path.stat().st_size / (1024*1024):.1f} MB")
            
            # Load checkpoint with CPU mapping to avoid CUDA issues
            checkpoint = torch.load(model_path, map_location='cpu')
            print(f"Checkpoint loaded, type: {type(checkpoint)}")
            
            # Handle different checkpoint formats
            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                    print("Using 'model_state_dict' from checkpoint")
                elif 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                    print("Using 'state_dict' from checkpoint")
                else:
                    # Assume the entire dict is the state dict
                    state_dict = checkpoint
                    print("Using entire checkpoint as state_dict")
            else:
                # Checkpoint is directly the state dict
                state_dict = checkpoint
                print("Checkpoint is direct state_dict")
            
            print(f"State dict keys: {len(state_dict)} parameters")
            
            # Load state dict with strict=False to handle potential mismatches
            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
            
            if missing_keys:
                print(f"Warning: Missing keys in state dict: {missing_keys}")
            if unexpected_keys:
                print(f"Warning: Unexpected keys in state dict: {unexpected_keys}")
            
            print("Model state loaded successfully")
            return model
            
        except Exception as e:
            print(f"Error loading model: {e}")
            print(f"Error type: {type(e).__name__}")
            import traceback
            traceback.print_exc()
            return None
    
    def predict_emotions(self, text: str, threshold: float = 0.3) -> Dict[str, Any]:
        """Predict emotions for a given text with comprehensive mapping."""
        if not text or not text.strip():
            return self._empty_prediction()
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.config['max_length'],
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # Predict
        with torch.no_grad():
            emo_logits, ekm_logits, snt_logits = self.model(input_ids, attention_mask)
            
            # Convert to probabilities
            emo_probs = torch.sigmoid(emo_logits).cpu().numpy()[0]
            ekm_probs = torch.sigmoid(ekm_logits).cpu().numpy()[0]
            snt_probs = torch.softmax(snt_logits, dim=-1).cpu().numpy()[0]
        
        # Use raw model outputs without normalization
        # Just convert sigmoid outputs to percentages directly
        
        # Process fine-grained emotions with mapping to Ekman
        emotion_results = []
        ekman_mapped = defaultdict(float)
        sentiment_mapped = defaultdict(float)
        
        # Apply Reddit-specific filtering and get top emotions
        emotion_results = []
        for i, (emotion, prob) in enumerate(zip(self.emotions, emo_probs)):
            # Use lower threshold for initial detection
            if prob >= threshold:
                emotion_results.append({
                    'emotion': emotion,
                    'confidence': float(prob),
                    'emoji': self.emotion_emojis.get(emotion, '😐')
                })
                
                # Map to Ekman emotions
                for ekman_cat, emotions_list in self.ekman_mapping.items():
                    if emotion in emotions_list:
                        ekman_mapped[ekman_cat] += float(prob)
                
                # Map to sentiment
                for sent_cat, emotions_list in self.sentiment_mapping.items():
                    if emotion in emotions_list:
                        sentiment_mapped[sent_cat] += float(prob)
        
        # Show all emotions detected by the model without filtering
        # Use very low threshold to capture all model outputs
        min_confidence = 0.001  # Show almost all emotions the model detects
        emotion_results = [e for e in emotion_results if e['confidence'] >= min_confidence]
        
        # No normalization - show raw model confidence as percentages
        
        # Sort by confidence
        emotion_results.sort(key=lambda x: x['confidence'], reverse=True)
        
        # Process direct Ekman predictions and combine with mapped
        ekman_results = []
        for i, (ekman, prob) in enumerate(zip(self.ekman_emotions, ekm_probs)):
            # Combine direct prediction with mapped emotions
            combined_prob = max(float(prob), ekman_mapped.get(ekman, 0.0))
            if combined_prob >= threshold:
                ekman_results.append({
                    'emotion': ekman,
                    'confidence': float(combined_prob),
                    'source': 'direct' if float(prob) > ekman_mapped.get(ekman, 0.0) else 'mapped'
                })
        
        # No normalization for Ekman results - show raw model outputs
        ekman_results.sort(key=lambda x: x['confidence'], reverse=True)
        
        # Process sentiment with both direct and mapped predictions
        sentiment_idx = np.argmax(snt_probs)
        direct_sentiment = self.sentiments[sentiment_idx]
        direct_confidence = float(snt_probs[sentiment_idx])
        
        # Find best mapped sentiment
        mapped_sentiment = max(sentiment_mapped.items(), key=lambda x: x[1]) if sentiment_mapped else (None, 0.0)
        
        # Use the higher confidence prediction
        if mapped_sentiment[1] > direct_confidence and mapped_sentiment[0]:
            final_sentiment = mapped_sentiment[0]
            final_confidence = float(mapped_sentiment[1])
            source = 'mapped'
        else:
            final_sentiment = direct_sentiment
            final_confidence = float(direct_confidence)
            source = 'direct'
        
        # Raw sentiment distribution without normalization
        raw_distribution = {
            'positive': float(snt_probs[0]) + sentiment_mapped.get('positive', 0.0),
            'negative': float(snt_probs[1]) + sentiment_mapped.get('negative', 0.0),
            'ambiguous': float(snt_probs[2]) + sentiment_mapped.get('ambiguous', 0.0)
        }
        
        sentiment_result = {
            'sentiment': final_sentiment,
            'confidence': float(final_confidence),  # Raw confidence without capping
            'source': source,
            'distribution': raw_distribution,  # Raw distribution without normalization
            'mapped_scores': dict(sentiment_mapped)
        }
        
        return {
            'fine_emotions': emotion_results,  # All detected emotions
            'ekman_emotions': ekman_results,   # All Ekman emotions
            'sentiment': sentiment_result,
            'text_preview': text[:200] + '...' if len(text) > 200 else text,
            'emotion_count': len(emotion_results),
            'ekman_count': len(ekman_results)
        }
    
    def analyze_post(self, post_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze emotions in a Reddit post and its comments with comprehensive mapping."""
        results = {
            'post_info': {
                'id': post_data.get('id'),
                'title': post_data.get('title', ''),
                'author': post_data.get('author'),
                'score': post_data.get('score', 0),
                'num_comments': len(post_data.get('comments', [])),
                'url': post_data.get('url', '')
            },
            'title_emotions': None,
            'post_text_emotions': None,
            'comments_analysis': [],
            'emotion_summary': {
                'fine_emotions': defaultdict(float),
                'ekman_emotions': defaultdict(float),
                'sentiment_scores': defaultdict(float)
            },
            'overall_emotions': None,
            'overall_ekman': None,
            'overall_sentiment': None
        }
        
        # Analyze title
        if 'title' in post_data and post_data['title']:
            results['title_emotions'] = self.predict_emotions(post_data['title'])
            self._update_comprehensive_summary(results, results['title_emotions'], weight=1.5)  # Title gets higher weight
        
        # Analyze post text
        if post_data.get('selftext'):
            results['post_text_emotions'] = self.predict_emotions(post_data['selftext'])
            self._update_comprehensive_summary(results, results['post_text_emotions'], weight=1.2)  # Post text gets medium weight
        
        # Analyze comments (limit to 100 for comprehensive analysis)
        for comment in post_data.get('comments', [])[:100]:
            comment_text = comment.get('body', '')
            if comment_text and comment_text not in ['[deleted]', '[removed]'] and len(comment_text.strip()) > 10:
                comment_emotions = self.predict_emotions(comment_text)
                comment_analysis = {
                    'id': comment.get('id'),
                    'author': comment.get('author'),
                    'score': comment.get('score', 0),
                    'text_preview': comment_text[:150] + '...' if len(comment_text) > 150 else comment_text,
                    'emotions': comment_emotions
                }
                results['comments_analysis'].append(comment_analysis)
                
                # Weight comments by their score (popular comments get more weight)
                comment_weight = max(0.5, min(2.0, 1.0 + (comment.get('score', 0) / 50.0)))
                self._update_comprehensive_summary(results, comment_emotions, weight=comment_weight)
        
        # Calculate overall results
        self._calculate_overall_results(results)
        
        return results
    
    def _update_comprehensive_summary(self, results: Dict[str, Any], emotion_prediction: Dict[str, Any], weight: float = 1.0):
        """Update comprehensive emotion summary with weighted scores."""
        if not emotion_prediction:
            return
        
        # Add fine emotions
        for emotion_data in emotion_prediction.get('fine_emotions', []):
            emotion = emotion_data['emotion']
            confidence = emotion_data['confidence']
            results['emotion_summary']['fine_emotions'][emotion] += confidence * weight
        
        # Add Ekman emotions
        for ekman_data in emotion_prediction.get('ekman_emotions', []):
            ekman = ekman_data['emotion']
            confidence = ekman_data['confidence']
            results['emotion_summary']['ekman_emotions'][ekman] += confidence * weight
        
        # Add sentiment
        sentiment_data = emotion_prediction.get('sentiment', {})
        if sentiment_data:
            sentiment = sentiment_data['sentiment']
            confidence = sentiment_data['confidence']
            results['emotion_summary']['sentiment_scores'][sentiment] += confidence * weight
            
            # Also add distribution scores
            for sent_type, score in sentiment_data.get('distribution', {}).items():
                results['emotion_summary']['sentiment_scores'][sent_type] += score * weight * 0.5
    
    def _calculate_overall_results(self, results: Dict[str, Any]):
        """Calculate overall emotion, Ekman, and sentiment results."""
        summary = results['emotion_summary']
        
        # Overall fine emotions
        if summary['fine_emotions']:
            emotion_list = [
                {'emotion': emotion, 'score': float(score)}
                for emotion, score in summary['fine_emotions'].items()
            ]
            emotion_list.sort(key=lambda x: x['score'], reverse=True)
            
            results['overall_emotions'] = {
                'top_emotions': emotion_list[:10],  # Top 10 emotions
                'all_emotions': emotion_list,
                'total_analyzed': len(results['comments_analysis']) + 
                                (1 if results['title_emotions'] else 0) + 
                                (1 if results['post_text_emotions'] else 0)
            }
        
        # Overall Ekman emotions
        if summary['ekman_emotions']:
            ekman_list = [
                {'emotion': ekman, 'score': float(score)}
                for ekman, score in summary['ekman_emotions'].items()
            ]
            ekman_list.sort(key=lambda x: x['score'], reverse=True)
            
            results['overall_ekman'] = {
                'top_ekman': ekman_list,
                'dominant_ekman': ekman_list[0] if ekman_list else None
            }
        
        # Overall sentiment
        if summary['sentiment_scores']:
            sentiment_list = [
                {'sentiment': sentiment, 'score': float(score)}
                for sentiment, score in summary['sentiment_scores'].items()
            ]
            sentiment_list.sort(key=lambda x: x['score'], reverse=True)
            
            # Calculate percentages
            total_score = sum(item['score'] for item in sentiment_list)
            if total_score > 0:
                for item in sentiment_list:
                    item['percentage'] = float((item['score'] / total_score) * 100)
            
            results['overall_sentiment'] = {
                'dominant_sentiment': sentiment_list[0] if sentiment_list else None,
                'sentiment_distribution': sentiment_list,
                'sentiment_summary': {
                    item['sentiment']: {
                        'score': float(item['score']),
                        'percentage': float(item.get('percentage', 0))
                    }
                    for item in sentiment_list
                }
            }
    
    def _update_emotion_summary(self, results: Dict[str, Any], emotion_prediction: Dict[str, Any], weight: float = 1.0):
        """Update emotion summary with weighted scores."""
        if not emotion_prediction:
            return
        
        # Add fine emotions
        for emotion_data in emotion_prediction.get('fine_emotions', []):
            emotion = emotion_data['emotion']
            confidence = emotion_data['confidence']
            results['emotion_summary'][emotion] += confidence * weight
        
        # Add sentiment as emotion
        sentiment_data = emotion_prediction.get('sentiment', {})
        if sentiment_data:
            sentiment = sentiment_data['sentiment']
            confidence = sentiment_data['confidence']
            results['emotion_summary'][f"sentiment_{sentiment}"] += confidence * weight
    
    def _empty_prediction(self) -> Dict[str, Any]:
        """Return empty prediction structure."""
        return {
            'fine_emotions': [],
            'ekman_emotions': [],
            'sentiment': {
                'sentiment': 'neutral',
                'confidence': 0.0,
                'distribution': {'positive': 0.0, 'negative': 0.0, 'ambiguous': 0.0}
            },
            'text_preview': ''
        }
