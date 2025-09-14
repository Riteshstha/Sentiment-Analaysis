# Reddit Sentiment Analysis System

A comprehensive web application for analyzing sentiment in Reddit posts and comments using machine learning. This project includes data collection, model training, and a web interface for analysis.

## 📋 Table of Contents
- [Features](#🎯-features)
- [Project Structure](#🏗️-project-structure)
- [Setup](#🛠️-setup)
- [Data Collection](#💾-data-collection)
- [Model Training](#🤖-model-training)
- [Web Application](#💻-web-application)
- [API Endpoints](#👥-api-endpoints)
- [Deployment](#🚀-deployment)
- [Contributing](#👋-contributing)
- [License](#📜-license)

## 🎯 Features

- **Post Analysis**: Analyze sentiment of Reddit post titles and text
- **Comment Analysis**: Sentiment analysis of post comments with confidence scores
- **Interactive Dashboard**: Visualize sentiment distribution and trends
- **Historical Analysis**: View and compare past analyses
- **Responsive Design**: Works on desktop and mobile devices

## 🏗️ Project Structure

```
Senti/
├── analysis_results/       # Stores analysis JSON files
├── models/                # Trained models and model-related code
├── static/                # Static files (CSS, JS, images)
│   ├── css/               # Stylesheets
│   └── js/                # JavaScript files
├── templates/             # HTML templates
├── tests/                 # Test files
├── src/                   # Source code
│   ├── __init__.py
│   ├── analysis/          # Sentiment analysis logic
│   │   └── sentiment_analyzer.py
│   ├── data/             # Data collection and processing
│   │   └── reddit_client.py
│   └── models/           # Model loading and prediction
│       └── sentiment_model.py
├── .env                    # Environment variables
├── .gitignore
├── app.py                 # Flask application
├── analyze_reddit.py      # Script for analyzing Reddit posts
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

## 🛠️ Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/reddit-sentiment-analysis.git
   cd reddit-sentiment-analysis
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   Create a `.env` file in the root directory with your Reddit API credentials:
   ```
   REDDIT_CLIENT_ID=your_client_id
   REDDIT_CLIENT_SECRET=your_client_secret
   REDDIT_USER_AGENT=your_user_agent
   FLASK_SECRET_KEY=your_secret_key
   ```

## 💾 Data Collection

### Using Reddit API
1. Register your application on [Reddit Apps](https://www.reddit.com/prefs/apps/) to get API credentials
2. The application uses PRAW (Python Reddit API Wrapper) to fetch posts and comments
3. Data is stored in JSON format in the `analysis_results/` directory

### Data Format
```json
{
  "post_info": {
    "title": "Post Title",
    "author": "author_name",
    "created_utc": "2023-01-01T00:00:00Z",
    "score": 100,
    "num_comments": 50,
    "url": "https://reddit.com/..."
  },
  "analysis": {
    "overall_sentiment": {
      "sentiment": "positive",
      "score": 0.85,
      "distribution": {
        "positive": 0.6,
        "neutral": 0.3,
        "negative": 0.1
      },
      "total_analyzed": 50
    },
    "comments_analysis": [
      {
        "body": "Comment text",
        "author": "commenter_name",
        "score": 10,
        "sentiment": "positive",
        "confidence": 0.92
      }
    ]
  },
  "timestamp": "2023-01-01T12:00:00Z"
}
```

## 🤖 Model Training

1. **Preprocessing**
   - Text cleaning (removing special characters, URLs, etc.)
   - Tokenization and lemmatization
   - Stop word removal

2. **Training**
   - The model is trained on a labeled dataset of Reddit comments
   - Uses scikit-learn's pipeline for text processing and classification
   - Model is saved as `models/sentiment_model.pkl`

3. **Evaluation**
   - Model performance is evaluated using accuracy, precision, recall, and F1-score
   - Confusion matrix is generated for detailed analysis

## 💻 Web Application

### Running the Application
```bash
python app.py
```

The application will be available at `http://localhost:8000`

### Features
- **Homepage**: Submit Reddit URLs and view past analyses
- **Analysis Page**: Detailed sentiment analysis with visualizations
- **Responsive Design**: Works on desktop and mobile devices
- **Interactive Charts**: Visual representation of sentiment distribution

## 👥 API Endpoints

### Analyze a Reddit Post
```
POST /analyze
Content-Type: application/x-www-form-urlencoded

url=https://www.reddit.com/r/subreddit/comments/post_id
```

### View Analysis
```
GET /analysis/<analysis_id>
```

## 🚀 Deployment

### Prerequisites
- Python 3.8+
- pip
- Redis (for session management in production)
- Gunicorn or uWSGI (for production WSGI server)

### Production Deployment
1. Install production dependencies:
   ```bash
   pip install gunicorn
   ```

2. Run with Gunicorn:
   ```bash
   gunicorn --bind 0.0.0.0:8000 app:app
   ```

3. Set up a reverse proxy (Nginx/Apache) for production use

## 👋 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

### 3. **Subreddit Analysis**
- Analyze multiple posts from any subreddit
- Compare sentiment across different communities
- Real-time analysis of hot/top posts

## 🛠️ Technical Implementation

### Data Pipeline
1. **Data Collection**
   - Uses PRAW (Python Reddit API Wrapper)
   - Handles rate limiting and error cases
   - Preserves post-comment relationships

2. **Text Processing**
   - Removes URLs, markdown, and special characters
   - Handles emojis and non-ASCII characters
   - Cleans and normalizes text for analysis

3. **Sentiment Analysis**
   - Pre-trained machine learning model
   - Provides confidence scores for predictions
   - Handles neutral sentiment classification
   - Tokenization and cleaning

3. **Sentiment Classification**
   - Fine-tuned Logistic Regression model
   - 3-class classification (Positive/Negative/Neutral)
   - Confidence scoring for predictions

### Model Performance
- **Accuracy**: 71.14%
- **Precision/Recall**:
  - Negative: 86% precision, 27% recall
  - Neutral: 66% precision, 88% recall
  - Positive: 80% precision, 67% recall

## 🚀 Quick Start

1. **Install Dependencies**
   ```bash
   pip install praw pandas scikit-learn textblob
   ```

2. **Run the Analysis**
   ```bash
   python reddit_post_sentiment.py
   ```
   
   Enter any subreddit name when prompted (e.g., "askreddit", "worldnews") or type 'quit' to exit.

## 📂 Project Structure

- `reddit_post_sentiment.py` - Main application for post-level analysis
- `sentiment_model.pkl` - Trained sentiment classification model
- `reddit_balanced_dataset_labeled.csv` - Labeled training data
- `simple_train.py` - Script for retraining the model

## 📊 Sample Output

```
POST: What has never come back after the covid pandemic?
Author: aaronstudds | Score: 53 | Comments: 162
Title Sentiment: 😐 NEUTRAL (confidence: 0.635)
Post Text Sentiment: 😊 POSITIVE (confidence: 0.555)
Overall Post Sentiment: 😐 NEUTRAL
Distribution: {'neutral': 16, 'negative': 1, 'positive': 2}
```

## 📝 Notes
- The model works best with English text
- Performance may vary by subreddit topic
- For best results, analyze posts with 5+ comments

## 📈 Future Improvements
- Add more training data for better accuracy
- Implement sentiment trend analysis over time
- Add support for more social media platforms
- Create a web interface for easier interaction

## 🤝 Contributing
Feel free to submit issues and enhancement requests!

---
Created with ❤️ for sentiment analysis research
