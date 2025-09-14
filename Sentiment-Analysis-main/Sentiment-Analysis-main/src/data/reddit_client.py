import os
import praw
from typing import List, Dict, Any, Optional
from datetime import datetime
from dotenv import load_dotenv

class RedditClient:
    """Client for interacting with Reddit API."""
    
    def __init__(self):
        """Initialize Reddit client using environment variables."""
        load_dotenv()
        self.reddit = praw.Reddit(
            client_id=os.getenv("REDDIT_CLIENT_ID"),
            client_secret=os.getenv("REDDIT_CLIENT_SECRET"),
            user_agent=os.getenv("REDDIT_USER_AGENT")
        )
    
    def fetch_post(self, post_url: str) -> Optional[Dict[str, Any]]:
        """Fetch a single post and its comments by URL."""
        try:
            submission = self.reddit.submission(url=post_url)
            submission.comments.replace_more(limit=0)  # Remove 'load more comments' placeholders
            return self._format_post(submission)
        except Exception as e:
            print(f"Error fetching post: {e}")
            return None
    
    def fetch_posts_from_subreddit(self, subreddit_name: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Fetch multiple posts from a subreddit."""
        try:
            subreddit = self.reddit.subreddit(subreddit_name)
            return [
                self._format_post(submission) 
                for submission in subreddit.hot(limit=limit)
            ]
        except Exception as e:
            print(f"Error fetching from subreddit: {e}")
            return []
    
    def get_post_and_comments(self, post_id: str) -> Dict[str, Any]:
        """
        Fetch a post and its comments by post ID.
        
        Args:
            post_id: The Reddit post ID
            
        Returns:
            Dictionary containing post info and comments
        """
        try:
            submission = self.reddit.submission(id=post_id)
            submission.comments.replace_more(limit=0)  # Remove 'load more comments' placeholders
            
            # Format post info
            post_info = {
                'id': submission.id,
                'title': submission.title,
                'author': str(submission.author),
                'score': submission.score,
                'num_comments': submission.num_comments,
                'created_utc': submission.created_utc,
                'url': f"https://www.reddit.com{submission.permalink}",
                'selftext': submission.selftext,
                'subreddit': str(submission.subreddit)
            }
            
            # Format comments
            comments = [
                {
                    'id': comment.id,
                    'author': str(comment.author) if comment.author else '[deleted]',
                    'body': comment.body,
                    'score': comment.score,
                    'created_utc': comment.created_utc,
                    'permalink': f"https://www.reddit.com{comment.permalink}"
                }
                for comment in submission.comments.list()
                if comment.body not in ['[deleted]', '[removed]']
            ]
            
            return {
                'post_info': post_info,
                'comments': comments
            }
            
        except Exception as e:
            print(f"Error in get_post_and_comments: {e}")
            raise
    
    def _format_post(self, submission) -> Dict[str, Any]:
        """Format a Reddit submission into a structured dictionary."""
        return {
            'id': submission.id,
            'title': submission.title,
            'author': str(submission.author),
            'score': submission.score,
            'num_comments': submission.num_comments,
            'created_utc': submission.created_utc,
            'url': submission.url,
            'selftext': submission.selftext,
            'comments': [
                {
                    'id': comment.id,
                    'author': str(comment.author) if comment.author else '[deleted]',
                    'body': comment.body,
                    'score': comment.score,
                    'created_utc': comment.created_utc
                }
                for comment in submission.comments.list()
                if comment.body not in ['[deleted]', '[removed]']
            ]
        }
