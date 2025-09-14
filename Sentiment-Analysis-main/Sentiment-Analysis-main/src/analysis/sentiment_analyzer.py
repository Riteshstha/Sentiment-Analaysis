import os
from typing import Dict, List, Any, Optional
from collections import Counter
from ..models.sentiment_model import SentimentModel
from ..utils.text_processing import clean_text

class SentimentAnalyzer:
    """Analyze sentiment of Reddit posts and comments."""
    
    def __init__(self, model_path: str = os.path.join('models', 'sentiment_model.pkl')):
        """Initialize with a trained sentiment model."""
        self.model = SentimentModel(model_path)
    
    def analyze_post(self, post_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze sentiment of a post and its comments."""
        results = {
            'post_info': {
                'id': post_data.get('id'),
                'title': post_data.get('title', ''),
                'author': post_data.get('author'),
                'score': post_data.get('score', 0),
                'num_comments': len(post_data.get('comments', [])),
                'url': post_data.get('url', '')
            },
            'title_sentiment': None,
            'post_text_sentiment': None,
            'comments_analysis': [],
            'sentiment_summary': {
                'positive': 0,
                'neutral': 0,
                'negative': 0,
                'total_analyzed': 0
            },
            'overall_sentiment': None
        }
        
        # Analyze title
        if 'title' in post_data:
            clean_title = clean_text(post_data['title'])
            if clean_title:
                sentiment, confidence = self.model.predict_sentiment(clean_title)
                results['title_sentiment'] = {
                    'sentiment': sentiment,
                    'confidence': confidence,
                    'text': clean_title[:200] + '...' if len(clean_title) > 200 else clean_title
                }
                self._update_sentiment_summary(results, sentiment, confidence)
        
        # Analyze post text
        if post_data.get('selftext'):
            clean_selftext = clean_text(post_data['selftext'])
            if clean_selftext:
                sentiment, confidence = self.model.predict_sentiment(clean_selftext)
                results['post_text_sentiment'] = {
                    'sentiment': sentiment,
                    'confidence': confidence,
                    'text': clean_selftext[:200] + '...' if len(clean_selftext) > 200 else clean_selftext
                }
                self._update_sentiment_summary(results, sentiment, confidence)
        
        # Analyze comments
        for comment in post_data.get('comments', [])[:100]:  # Limit to first 100 comments
            clean_comment = clean_text(comment.get('body', ''))
            if clean_comment:
                sentiment, confidence = self.model.predict_sentiment(clean_comment)
                comment_analysis = {
                    'id': comment.get('id'),
                    'author': comment.get('author'),
                    'text': clean_comment[:150] + '...' if len(clean_comment) > 150 else clean_comment,
                    'sentiment': sentiment,
                    'confidence': confidence,
                    'score': comment.get('score', 0)
                }
                results['comments_analysis'].append(comment_analysis)
                self._update_sentiment_summary(results, sentiment, confidence, weight=0.8)  # Slightly lower weight for comments
        
        # Calculate overall sentiment
        if results['sentiment_summary']['total_analyzed'] > 0:
            sentiment_scores = {
                'positive': results['sentiment_summary']['positive'],
                'neutral': results['sentiment_summary']['neutral'],
                'negative': results['sentiment_summary']['negative']
            }
            
            results['overall_sentiment'] = {
                'sentiment': max(sentiment_scores.items(), key=lambda x: x[1])[0],
                'distribution': sentiment_scores,
                'total_analyzed': results['sentiment_summary']['total_analyzed']
            }
        
        return results
    
    def _update_sentiment_summary(self, results: Dict[str, Any], sentiment: str, confidence: float, weight: float = 1.0) -> None:
        """Update sentiment summary with weighted confidence scores."""
        if sentiment in results['sentiment_summary']:
            results['sentiment_summary'][sentiment] += confidence * weight
            results['sentiment_summary']['total_analyzed'] += 1
