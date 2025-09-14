#!/usr/bin/env python3
"""
Reddit Sentiment Analysis Tool
-----------------------------
Analyze sentiment of Reddit posts and comments using machine learning.
"""
import os
import sys
import json
from datetime import datetime
from typing import Optional

# Add src to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data.reddit_client import RedditClient
from src.analysis.sentiment_analyzer import SentimentAnalyzer

def print_analysis_results(results: dict) -> None:
    """Print analysis results in a user-friendly format."""
    post = results['post_info']
    
    print("\n" + "="*80)
    print(f"POST: {post['title']}")
    print(f"Author: {post['author']} | Score: {post['score']} | Comments: {post['num_comments']}")
    print("="*80)
    
    # Print title sentiment
    if results['title_sentiment']:
        ts = results['title_sentiment']
        print(f"Title Sentiment: {ts['sentiment'].upper()} (confidence: {ts['confidence']:.2f})")
    
    # Print post text sentiment if available
    if results['post_text_sentiment']:
        ps = results['post_text_sentiment']
        print(f"Post Text: {ps['text']}")
        print(f"Sentiment: {ps['sentiment'].upper()} (confidence: {ps['confidence']:.2f})")
    
    # Print overall sentiment
    if results['overall_sentiment']:
        overall = results['overall_sentiment']
        print(f"\nOverall Sentiment: {overall['sentiment'].upper()}")
        print("Sentiment Distribution:")
        for sentiment, score in overall['distribution'].items():
            print(f"- {sentiment.upper()}: {score:.2f}")
    
    # Print top comments
    if results['comments_analysis']:
        print("\nTop Comments Analysis:")
        for i, comment in enumerate(sorted(
            results['comments_analysis'], 
            key=lambda x: x['score'], 
            reverse=True
        )[:5], 1):
            print(f"{i}. {comment['sentiment'].upper()} (score: {comment['score']}, conf: {comment['confidence']:.2f})")
            print(f"   {comment['text']}\n")

def save_analysis(results: dict, filename: Optional[str] = None) -> str:
    """Save analysis results to a JSON file."""
    if not filename:
        post_id = results['post_info']['id']
        filename = f"{post_id}_analysis.json"
    
    with open(filename, 'w') as f:
        json.dump(results, f, indent=2)
    
    return filename

def main():
    print("\n" + "="*80)
    print("REDDIT SENTIMENT ANALYZER")
    print("="*80)
    
    # Initialize clients
    try:
        reddit = RedditClient()
        analyzer = SentimentAnalyzer(model_path=os.path.join('models', 'sentiment_model.pkl'))
    except Exception as e:
        print(f"Error initializing: {e}")
        print("Please check your .env file and model path.")
        return
    
    while True:
        print("\nOptions:")
        print("1. Analyze a Reddit post URL")
        print("2. Analyze posts from a subreddit")
        print("3. Exit")
        
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == '1':
            url = input("\nEnter Reddit post URL: ").strip()
            if not url:
                continue
                
            print("\n[LOG] Fetching post...")
            post = reddit.fetch_post(url)
            if not post:
                print("Error: Could not fetch post. Please check the URL and try again.")
                continue
                
            print("[LOG] Analyzing post...")
            results = analyzer.analyze_post(post)
            print_analysis_results(results)
            
            if input("\nSave analysis to file? (y/n): ").lower() == 'y':
                filename = save_analysis(results)
                print(f"[LOG] Analysis saved to {filename}")
        
        elif choice == '2':
            subreddit = input("\nEnter subreddit name (e.g., 'python'): ").strip()
            if not subreddit:
                continue
                
            limit = min(3, int(input("Number of posts to analyze (max 3): ") or 1))
            
            print(f"\n[LOG] Fetching {limit} posts from r/{subreddit}...")
            posts = reddit.fetch_posts_from_subreddit(subreddit, limit=limit)
            
            for post in posts:
                print(f"\n[LOG] Analyzing post: {post['title'][:60]}...")
                results = analyzer.analyze_post(post)
                print_analysis_results(results)
                
                if input("\nSave this analysis? (y/n): ").lower() == 'y':
                    filename = save_analysis(results)
                    print(f"[LOG] Analysis saved to {filename}")
        
        elif choice == '3':
            print("\nGoodbye!")
            break
        
        else:
            print("\nInvalid choice. Please try again.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nOperation cancelled by user.")
    except Exception as e:
        print(f"\nAn error occurred: {e}")
        print("Please check your input and try again.")
