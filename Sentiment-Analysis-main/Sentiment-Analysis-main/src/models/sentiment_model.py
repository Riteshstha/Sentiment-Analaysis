import os
import pickle
from pathlib import Path
from typing import Tuple, Dict, Any, Optional

class SentimentModel:
    """Wrapper class for sentiment analysis model with robust path resolution."""

    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the sentiment model.
        Priority for model file:
          1) model_path arg (absolute or relative)
          2) MODEL_PATH env var
          3) <project_root>/models/sentiment_model.pkl
        """
        self.model: Any = None
        self.vectorizer: Any = None
        self.label_map: Optional[Dict[str, int]] = None

        resolved_path = self._resolve_model_path(model_path)
        self._load_model(resolved_path)

    # ---------- Path resolution ----------
    def _resolve_model_path(self, model_path: Optional[str]) -> Path:
        # 1) explicit arg
        if model_path:
            p = Path(model_path).expanduser()
            if not p.is_absolute():
                p = (Path.cwd() / p).resolve()
            if p.is_file():
                return p

        # 2) env var
        env_path = os.getenv("MODEL_PATH")
        if env_path:
            p = Path(env_path).expanduser()
            if not p.is_absolute():
                p = (Path.cwd() / p).resolve()
            if p.is_file():
                return p

        # 3) default to <project_root>/models/sentiment_model.pkl
        # this file is expected at .../Sentiment-Analysis-main/ models / sentiment_model.pkl
        here = Path(__file__).resolve()
        project_root = here.parents[2] if len(here.parents) >= 3 else here.parents[-1]
        candidates = [
            project_root / "models" / "sentiment_model.pkl",
            here.parent.parent / "models" / "sentiment_model.pkl",  # src/... -> src/../models
        ]

        for p in candidates:
            if p.is_file():
                return p

        checked = []
        if model_path:
            checked.append(str(Path(model_path)))
        if env_path:
            checked.append(str(Path(env_path)))
        checked.extend(str(c) for c in candidates)

        raise FileNotFoundError(
            "Sentiment model file not found. Checked:\n- " + "\n- ".join(checked)
        )

    # ---------- Loading ----------
    def _load_model(self, model_path: Path) -> None:
        """Load the trained model and its components from a pickle."""
        try:
            with open(model_path, "rb") as f:
                obj = pickle.load(f)
        except Exception as e:
            raise Exception(f"Failed to load model from {model_path}: {e}")

        # Support either a dict bundle or a plain estimator pickle
        if isinstance(obj, dict):
            self.model = obj.get("model", obj)
            self.vectorizer = obj.get("vectorizer")
            self.label_map = obj.get("label_map")
        else:
            self.model = obj
            # Vectorizer / label_map may be saved separately — keep None if absent
            self.vectorizer = None
            self.label_map = None

        if self.model is None:
            raise ValueError(f"Model is None after loading from {model_path}")

        # Optional gentle checks
        if self.vectorizer is None:
            # You can choose to raise here if vectorizer is required for your pipeline
            # raise ValueError("Vectorizer missing from model bundle.")
            pass
        if self.label_map is None and hasattr(self.model, "classes_"):
            # Build a default label map if classes_ exist (0..n-1 mapping)
            self.label_map = {str(cls): i for i, cls in enumerate(getattr(self.model, "classes_"))}

    # ---------- Inference ----------
    def predict_sentiment(self, text: str) -> Tuple[str, float]:
        """Predict sentiment of a given text. Returns (label, confidence)."""
        if not text or self.model is None:
            return "neutral", 0.0

        try:
            # Vectorize
            if self.vectorizer is not None:
                X = self.vectorizer.transform([text])
            else:
                # If your model expects raw text and handles its own featurization,
                # it should support passing a list of strings directly.
                X = [text]

            # Predict class
            pred = self.model.predict(X)[0]

            # Confidence
            prob: float = 0.0
            if hasattr(self.model, "predict_proba"):
                try:
                    proba_row = self.model.predict_proba(X)[0]
                    prob = float(max(proba_row))
                except Exception:
                    prob = 0.0
            elif hasattr(self.model, "decision_function"):
                # Convert decision score to a rough confidence proxy
                try:
                    score = self.model.decision_function(X)
                    # Handle binary (scalar) vs multiclass (array)
                    import numpy as np
                    arr = np.atleast_1d(score)
                    prob = float(1 / (1 + np.exp(-float(np.max(arr)))))  # sigmoid on max margin
                except Exception:
                    prob = 0.0

            # Map numeric class -> string label
            sentiment = None
            if self.label_map:
                reverse_label_map = {v: k for k, v in self.label_map.items()}
                # If pred itself is already a string (e.g., 'positive'), keep it
                sentiment = reverse_label_map.get(pred, str(pred))
            else:
                sentiment = str(pred)

            return sentiment, prob

        except Exception as e:
            print(f"Prediction error: {e}")
            return "neutral", 0.0
