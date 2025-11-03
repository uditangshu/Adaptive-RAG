
import json
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
# Import lazily in __init__ to avoid torch import unless needed
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import nltk

# Download NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('stopwords', quiet=True)
except:
    pass


class AccidentClassifier:
    """Classifies mining accidents into predefined categories."""
    
    def __init__(self, categories_path='data/accident_categories.json'):
        """Initialize the classifier."""
        try:
            with open(categories_path, 'r', encoding='utf-8') as f:
                self.categories = json.load(f)
        except FileNotFoundError:
            # Fallback categories
            self.categories = {
                "Ground movement": {
                    "0111": "Fall of roof",
                    "0112": "Fall of sides(other than overhangs)",
                },
            }
        
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
        except Exception:
            self.model = None
        self._build_category_embeddings()
    
    def _build_category_embeddings(self):
        """Create embeddings for category descriptions."""
        self.category_texts = {}
        self.category_embeddings = {}
        
        for category, codes in self.categories.items():
            for code, name in codes.items():
                text = f"{category}: {name}"
                self.category_texts[code] = text
                if self.model:
                    self.category_embeddings[code] = self.model.encode(text)
                else:
                    self.category_embeddings[code] = np.zeros((384,), dtype=float)
    
    def preprocess_text(self, text):
        """Clean and preprocess text for classification."""
        stop_words = set(stopwords.words('english'))
        
        # Additional mining-specific stopwords
        mining_stopwords = ["injury", "succumbed", "coal", "inflicted", 
                          "measuring", "almost", "died", "serious", "death"]
        stop_words.update(mining_stopwords)
        
        lemmatizer = WordNetLemmatizer()
        text = str(text).lower()
        text = re.sub(r"\d+[.0-9]*", "", text)
        text = re.sub("(\w)[(]", r"\1 (", text)
        
        tokens = word_tokenize(text)
        tokens = [w for w in tokens if len(w) > 1]
        tokens = [token for token in tokens if token.isalpha()]
        tokens = [lemmatizer.lemmatize(token) for token in tokens]
        tokens = [token for token in tokens if token not in stop_words]
        
        return " ".join(tokens)
    
    def classify_accident(self, description):
        if not description or pd.isna(description):
            return {"code": "0999", "category": "Unclassified", "confidence": 0.0}
        
        # Preprocess description
        preprocessed = self.preprocess_text(description)
        if not self.model:
            return {"code": "0999", "category": "Unclassified", "confidence": 0.0}
        desc_embedding = self.model.encode(preprocessed)
        
        # Find most similar category
        similarities = {}
        for code, cat_embedding in self.category_embeddings.items():
            similarity = cosine_similarity([desc_embedding], [cat_embedding])[0][0]
            similarities[code] = similarity
        
        # Get best match
        best_code = max(similarities, key=similarities.get)
        best_score = similarities[best_code]
        
        # Find category name
        category_name = "Unknown"
        for cat, codes in self.categories.items():
            if best_code in codes:
                category_name = cat
                break
        
        return {
            "code": best_code,
            "category": category_name,
            "confidence": float(best_score),
            "specific_type": self.category_texts.get(best_code, "Unknown")
        }
    
    def classify_batch(self, descriptions):
        """Classify multiple accident descriptions."""
        results = []
        for desc in descriptions:
            result = self.classify_accident(desc)
            results.append(result)
        return results