import os
import praw
import pickle
import re
import pandas as pd
from collections import Counter
from datetime import datetime

def load_model():
    """Load the trained sentiment model"""
    model_path = os.path.join('models', 'sentiment_model.pkl')
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    return model_data['model'], model_data['vectorizer'], model_data['label_map']

def clean_comment(text):
    """Clean comment text"""
    if not isinstance(text, str):
        return ""
    
    if text.lower() in ["[deleted]", "[removed]"]:
        return ""
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)
    # Remove markdown links
    text = re.sub(r'\[.*?\]\(.*?\)', '', text)
    # Remove emojis
    text = re.sub(r'[^\x00-\x7F]+', '', text)
    # Remove special characters
    text = re.sub(r'[^A-Za-z0-9\s]+', '', text)
    # Convert to lowercase
    text = text.lower()
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Skip very short comments
    if len(text.split()) < 3:
        return ""
    
    return text

def classify_sentiment(text, model, vectorizer, label_map):
    """Classify sentiment of text"""
    if not text:
        return "neutral", 0.0
    
    text_vec = vectorizer.transform([text])
    prediction = model.predict(text_vec)[0]
    probability = model.predict_proba(text_vec)[0]
    
    reverse_label_map = {v: k for k, v in label_map.items()}
    sentiment = reverse_label_map[prediction]
    confidence = max(probability)
    
    return sentiment, confidence

def get_post_with_comments(subreddit_name, post_limit=5):
    """Fetch posts with their comments from a subreddit"""
    reddit = praw.Reddit(
        client_id="jh7itGwlblG0kIqdsYDd9A",
        client_secret="",
        user_agent="Sentiment by Aware_Photograph_502"
    )
    
    subreddit = reddit.subreddit(subreddit_name)
    posts_data = []
    
    for submission in subreddit.hot(limit=post_limit):
        submission.comments.replace_more(limit=0)
        comments = []
        
        for comment in submission.comments.list()[:20]:  # Limit to 20 comments per post
            if hasattr(comment, 'body') and comment.body:
                comments.append({
                    'author': str(comment.author),
                    'body': comment.body,
                    'score': comment.score
                })
        
        posts_data.append({
            'post_id': submission.id,
            'title': submission.title,
            'selftext': submission.selftext,
            'author': str(submission.author),
            'score': submission.score,
            'num_comments': submission.num_comments,
            'url': submission.url,
            'comments': comments
        })
    
    return posts_data

def analyze_post_sentiment(post_data, model, vectorizer, label_map):
    """Analyze sentiment for a post and its comments"""
    results = {
        'post_info': {
            'id': post_data['post_id'],
            'title': post_data['title'],
            'author': post_data['author'],
            'score': post_data['score'],
            'num_comments': post_data['num_comments']
        },
        'title_sentiment': None,
        'post_text_sentiment': None,
        'comments_analysis': [],
        'overall_sentiment': None
    }
    
    # Analyze post title
    clean_title = clean_comment(post_data['title'])
    if clean_title:
        title_sentiment, title_confidence = classify_sentiment(clean_title, model, vectorizer, label_map)
        results['title_sentiment'] = {'sentiment': title_sentiment, 'confidence': title_confidence}
    
    # Analyze post text (if any)
    if post_data['selftext']:
        clean_selftext = clean_comment(post_data['selftext'])
        if clean_selftext:
            text_sentiment, text_confidence = classify_sentiment(clean_selftext, model, vectorizer, label_map)
            results['post_text_sentiment'] = {'sentiment': text_sentiment, 'confidence': text_confidence}
    
    # Analyze comments
    comment_sentiments = []
    for comment in post_data['comments']:
        clean_text = clean_comment(comment['body'])
        if clean_text:
            sentiment, confidence = classify_sentiment(clean_text, model, vectorizer, label_map)
            comment_analysis = {
                'author': comment['author'],
                'text': comment['body'][:100] + "..." if len(comment['body']) > 100 else comment['body'],
                'sentiment': sentiment,
                'confidence': confidence,
                'score': comment['score']
            }
            results['comments_analysis'].append(comment_analysis)
            comment_sentiments.append(sentiment)
    
    # Calculate overall post sentiment
    if comment_sentiments:
        sentiment_counts = Counter(comment_sentiments)
        # Weight by frequency and add title/post sentiment
        all_sentiments = comment_sentiments.copy()
        
        if results['title_sentiment']:
            all_sentiments.append(results['title_sentiment']['sentiment'])
        if results['post_text_sentiment']:
            all_sentiments.append(results['post_text_sentiment']['sentiment'])
        
        if all_sentiments:
            overall_counts = Counter(all_sentiments)
            most_common = overall_counts.most_common(1)[0]
            results['overall_sentiment'] = {
                'sentiment': most_common[0],
                'distribution': dict(overall_counts),
                'total_analyzed': len(all_sentiments)
            }
    
    return results

def main():
    print("[LOG] Loading sentiment model...")
    model, vectorizer, label_map = load_model()
    print("[LOG] Model loaded successfully!")
    
    print("\n" + "="*80)
    print("REDDIT POST & COMMENT SENTIMENT ANALYSIS")
    print("="*80)
    
    while True:
        subreddit_name = input("\nEnter subreddit name (or 'quit' to exit): ").strip()
        
        if subreddit_name.lower() in ['quit', 'exit', 'q']:
            break
        
        if not subreddit_name:
            continue
        
        try:
            print(f"\n[LOG] Fetching posts from r/{subreddit_name}...")
            posts = get_post_with_comments(subreddit_name, post_limit=3)
            
            if not posts:
                print("No posts found!")
                continue
            
            print(f"\n[LOG] Analyzing {len(posts)} posts...")
            
            for i, post in enumerate(posts, 1):
                print(f"\n{'='*80}")
                print(f"POST {i}: {post['title'][:60]}{'...' if len(post['title']) > 60 else ''}")
                print(f"{'='*80}")
                
                analysis = analyze_post_sentiment(post, model, vectorizer, label_map)
                
                # Display post info
                print(f"Author: {analysis['post_info']['author']} | Score: {analysis['post_info']['score']} | Comments: {analysis['post_info']['num_comments']}")
                
                # Display title sentiment
                if analysis['title_sentiment']:
                    sentiment = analysis['title_sentiment']['sentiment'].upper()
                    confidence = analysis['title_sentiment']['confidence']
                    emoji = "😊" if sentiment == "POSITIVE" else "😞" if sentiment == "NEGATIVE" else "😐"
                    print(f"Title Sentiment: {emoji} {sentiment} (confidence: {confidence:.3f})")
                
                # Display post text sentiment
                if analysis['post_text_sentiment']:
                    sentiment = analysis['post_text_sentiment']['sentiment'].upper()
                    confidence = analysis['post_text_sentiment']['confidence']
                    emoji = "😊" if sentiment == "POSITIVE" else "😞" if sentiment == "NEGATIVE" else "😐"
                    print(f"Post Text Sentiment: {emoji} {sentiment} (confidence: {confidence:.3f})")
                
                # Display overall sentiment
                if analysis['overall_sentiment']:
                    overall = analysis['overall_sentiment']['sentiment'].upper()
                    distribution = analysis['overall_sentiment']['distribution']
                    total = analysis['overall_sentiment']['total_analyzed']
                    emoji = "😊" if overall == "POSITIVE" else "😞" if overall == "NEGATIVE" else "😐"
                    print(f"Overall Post Sentiment: {emoji} {overall}")
                    print(f"Distribution: {distribution} (total: {total})")
                
                # Display top comments
                print(f"\nTop Comments Analysis:")
                print("-" * 60)
                for j, comment in enumerate(analysis['comments_analysis'][:5], 1):
                    sentiment = comment['sentiment'].upper()
                    emoji = "😊" if sentiment == "POSITIVE" else "😞" if sentiment == "NEGATIVE" else "😐"
                    print(f"{j}. {emoji} {sentiment} (conf: {comment['confidence']:.2f}) | Score: {comment['score']}")
                    print(f"   {comment['text']}")
                    print()
        
        except Exception as e:
            print(f"Error: {e}")
            print("Make sure the subreddit exists and is accessible.")

if __name__ == "__main__":
    main()
