from flask import Flask, render_template, request, jsonify
import os
import sys
import json
from datetime import datetime
from src.data.reddit_client import RedditClient
from src.analysis.sentiment_analyzer import SentimentAnalyzer
from src.analysis.cached_emotion_analyzer import get_emotion_analyzer, clear_cache
import uuid

# ---- Make Windows console UTF-8 safe (prevents UnicodeEncodeError) ----
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
os.environ.setdefault("PYTHONUTF8", "1")
# -----------------------------------------------------------------------

def datetimeformat(value, format='%Y-%m-%d %H:%M'):
    try:
        if isinstance(value, str):
            # Try ISO first; if that fails, try a couple of common formats
            try:
                value = datetime.fromisoformat(value)
            except ValueError:
                for fmt in ('%Y-%m-%d %H:%M:%S', '%Y-%m-%dT%H:%M:%S'):
                    try:
                        value = datetime.strptime(value, fmt)
                        break
                    except ValueError:
                        continue
        return value.strftime(format)
    except Exception:
        # Fallback to safe string
        return str(value)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'analysis_results'
app.config['SECRET_KEY'] = os.urandom(24)

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize Reddit client, Sentiment Analyzer, and Emotion Analyzer
reddit_client = RedditClient()
sentiment_analyzer = SentimentAnalyzer()

# Emotion analyzer may be heavy; if it fails to init, we keep the app running
try:
    emotion_analyzer = get_emotion_analyzer()
except Exception as e:
    app.logger.error(f"Failed to initialize emotion analyzer: {e}", exc_info=True)
    emotion_analyzer = None

app.jinja_env.filters['datetimeformat'] = datetimeformat

@app.context_processor
def inject_now():
    return {'now': datetime.utcnow()}

def _safe_load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def _extract_overall_sentiment_any_format(data):
    """
    Returns the overall_sentiment dict or None from either old or new format.
    Old: data['analysis']['overall_sentiment']
    New: data['sentiment_analysis']['overall_sentiment']
    """
    if not isinstance(data, dict):
        return None
    if 'analysis' in data and isinstance(data['analysis'], dict):
        return data['analysis'].get('overall_sentiment')
    if 'sentiment_analysis' in data and isinstance(data['sentiment_analysis'], dict):
        return data['sentiment_analysis'].get('overall_sentiment')
    return None

def _extract_timestamp_any_format(data):
    ts = data.get('timestamp')
    if ts:
        return ts
    # If missing, provide a best-effort "now"
    return datetime.utcnow().isoformat()

def load_past_analyses():
    past_analyses = {}
    try:
        for filename in os.listdir(app.config['UPLOAD_FOLDER']):
            if not filename.endswith('_analysis.json'):
                continue
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            try:
                analysis_data = _safe_load_json(filepath)
                analysis_id = filename.replace('_analysis.json', '')

                post_info = analysis_data.get('post_info')
                if not post_info:
                    app.logger.warning(f"Skipping {filename}: missing post_info")
                    continue

                overall_sentiment = _extract_overall_sentiment_any_format(analysis_data)
                emotion_analysis = analysis_data.get('emotion_analysis')
                timestamp = _extract_timestamp_any_format(analysis_data)

                past_analyses[analysis_id] = {
                    'post_info': post_info,
                    'overall_sentiment': overall_sentiment,
                    'emotion_analysis': emotion_analysis,
                    'timestamp': timestamp
                }

            except json.JSONDecodeError as je:
                app.logger.error(f"JSON decode error in {filename}: {str(je)}")
                # Remove corrupted file if possible
                try:
                    os.remove(filepath)
                    app.logger.info(f"Removed corrupted file: {filename}")
                except Exception:
                    pass
            except Exception as fe:
                app.logger.error(f"Error loading file {filename}: {str(fe)}", exc_info=True)
    except Exception as e:
        app.logger.error(f"Error accessing analysis folder: {str(e)}", exc_info=True)

    return past_analyses

def _timestamp_key(ts):
    # Sort helper: ensures robust sorting even if non-ISO sneaks in
    try:
        return datetime.fromisoformat(ts)
    except Exception:
        try:
            return datetime.strptime(ts, '%Y-%m-%d %H:%M:%S')
        except Exception:
            return datetime.min

@app.route('/')
@app.route('/index')
def index():
    past_analyses = load_past_analyses()
    # Sort by timestamp, newest first
    sorted_items = sorted(
        past_analyses.items(),
        key=lambda item: _timestamp_key(item[1].get('timestamp', '1970-01-01T00:00:00')),
        reverse=True
    )
    sorted_analyses = dict(sorted_items)
    return render_template('index.html', past_analyses=sorted_analyses)

@app.route('/analyze', methods=['POST'])
def analyze():
    url = request.form.get('url')
    if not url:
        return jsonify({'error': 'URL is required'}), 400

    try:
        # Extract post ID from URL or raw ID
        if 'comments/' in url:
            post_id = url.split('/comments/')[-1].split('/')[0]
        else:
            post_id = url.rstrip('/').split('/')[-1]

        # Get post data
        post_data = reddit_client.get_post_and_comments(post_id)

        # Analyze sentiment
        sentiment_analysis = sentiment_analyzer.analyze_post(post_data)

        # Analyze emotions (optional if analyzer is available)
        emotion_analysis = None
        if emotion_analyzer is not None:
            try:
                emotion_analysis = emotion_analyzer.analyze_post(post_data)
            except Exception as ee:
                app.logger.error(f"Emotion analysis failed: {ee}", exc_info=True)

        # Save analysis to file
        analysis_id = str(uuid.uuid4())
        filename = f"{analysis_id}_analysis.json"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

        payload = {
            'post_info': post_data.get('post_info', {}),
            'sentiment_analysis': sentiment_analysis,
            'emotion_analysis': emotion_analysis,
            'timestamp': datetime.utcnow().isoformat()
        }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

        return jsonify({
            'post_id': analysis_id,
            'post_title': post_data.get('post_info', {}).get('title', '')
        })

    except Exception as e:
        app.logger.error(f"Error analyzing post: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to analyze post. Please check the URL and try again.'}), 500

@app.route('/emotion-mapping')
def emotion_mapping():
    return render_template('emotion_mapping.html')

@app.route('/clear-cache')
def clear_emotion_cache():
    try:
        clear_cache()
        return jsonify({'status': 'success', 'message': 'Emotion analyzer cache cleared. Restart the app to reload with latest changes.'})
    except Exception as e:
        app.logger.error(f"Failed to clear cache: {e}", exc_info=True)
        return jsonify({'status': 'error', 'message': 'Failed to clear cache.'}), 500

@app.route('/analysis/<analysis_id>')
def view_analysis(analysis_id):
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"{analysis_id}_analysis.json")

    if not os.path.exists(filepath):
        return render_template('404.html'), 404

    try:
        data = _safe_load_json(filepath)

        # Handle both old and new data formats
        if 'analysis' in data and isinstance(data['analysis'], dict):
            # Old format
            analysis = data['analysis']
            emotion_analysis = None
        else:
            # New format
            analysis = data.get('sentiment_analysis', {}) or {}
            emotion_analysis = data.get('emotion_analysis', {}) or {}

        # Ensure all expected sentiment keys exist
        sentiment_dist = {}
        overall = analysis.get('overall_sentiment') if isinstance(analysis, dict) else None
        if isinstance(overall, dict):
            sentiment_dist = overall.get('distribution', {}) or {}
        # defaults
        sentiment_dist.setdefault('positive', 0)
        sentiment_dist.setdefault('neutral', 0)
        sentiment_dist.setdefault('negative', 0)

        # Calculate total analyzed for progress bars
        total = 1
        if isinstance(overall, dict):
            total = overall.get('total_analyzed', 1) or 1

        # Build list of all past analyses (excluding current), handling both formats
        past_analyses = {}
        try:
            for fname in os.listdir(app.config['UPLOAD_FOLDER']):
                if not fname.endswith('_analysis.json'):
                    continue
                if fname == f"{analysis_id}_analysis.json":
                    continue
                p_path = os.path.join(app.config['UPLOAD_FOLDER'], fname)
                try:
                    past_data = _safe_load_json(p_path)
                except Exception:
                    continue

                past_id = fname.replace('_analysis.json', '')
                past_post_info = past_data.get('post_info', {})
                past_overall = _extract_overall_sentiment_any_format(past_data)
                past_ts = _extract_timestamp_any_format(past_data)

                past_analyses[past_id] = {
                    'post_info': past_post_info,
                    'overall_sentiment': past_overall,
                    'timestamp': past_ts
                }
        except Exception as e:
            app.logger.error(f"Error loading past analyses: {str(e)}", exc_info=True)

        return render_template(
            'analysis.html',
            post_info=data.get('post_info', {}),
            analysis=analysis,
            emotion_analysis=emotion_analysis,
            sentiment_dist=sentiment_dist,
            total_analyzed=total,
            past_analyses=past_analyses,
            current_analysis_id=analysis_id
        )

    except Exception as e:
        app.logger.error(f"Error loading analysis {analysis_id}: {str(e)}", exc_info=True)
        return render_template(
            'error.html',
            error_message="Failed to load analysis. The analysis may be corrupted."
        ), 500

@app.route('/health')
def health():
    return jsonify({"status": "ok", "time": datetime.utcnow().isoformat()})

# Error handlers
@app.errorhandler(404)
def not_found_error(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template(
        'error.html',
        error_message="An unexpected error occurred. Please try again later."
    ), 500

if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    # Use 0.0.0.0 for container access; change to '127.0.0.1' if you prefer local only.
    app.run(debug=True, host='0.0.0.0', port=8000)
