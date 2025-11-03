import pandas as pd
import numpy as np
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import nltk
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation, TruncatedSVD, NMF
try:
    nltk.download('punkt', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('stopwords', quiet=True)
except:
    pass

class TopicModeler:
    
    def __init__(self):
        """Initialize the topic modeler."""
        self.stop_words = set(stopwords.words('english'))
        mining_stopwords = ["injury", "succumbed", "coal", "inflicted", 
                           "measuring", "died", "serious", "death", 
                           "height", "thick", "width", "mine", "person"]
        self.stop_words.update(mining_stopwords)
        
        self.lemmatizer = WordNetLemmatizer()
        self.fitted_model = None
    
    def preprocess_text(self, text):
        """Clean and preprocess text for topic modeling."""
        text = str(text).lower()
        text = re.sub(r"\d+[.0-9]*", "", text)
        text = re.sub("(\w)[(]", r"\1 (", text)
        
        tokens = word_tokenize(text)
        tokens = [w for w in tokens if len(w) > 1]
        tokens = [token for token in tokens if token.isalpha()]
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens]
        tokens = [token for token in tokens if token not in self.stop_words]
        
        return " ".join(tokens)
    
    def preprocess_documents(self, documents):
        """Preprocess a list of documents."""
        return [self.preprocess_text(doc) for doc in documents]
    
    def fit_lda(self, documents, n_topics=10, n_iter=100):
        """
        Fit LDA (Latent Dirichlet Allocation) model.
        
        Args:
            documents: List of preprocessed documents
            n_topics: Number of topics to extract
            n_iter: Number of iterations
            
        Returns:
            dict: Topics with top words
        """
        preprocessed = self.preprocess_documents(documents)
        
        # Create count matrix
        count_vectorizer = CountVectorizer(
            max_df=0.95, min_df=2, 
            max_features=1000, 
            ngram_range=(1, 2)
        )
        doc_term_matrix = count_vectorizer.fit_transform(preprocessed)
        
        # Fit LDA
        lda = LatentDirichletAllocation(
            n_components=n_topics, 
            random_state=42, 
            n_jobs=-1,
            max_iter=n_iter
        )
        lda.fit(doc_term_matrix)
        
        # Extract topics
        topics = {}
        feature_names = count_vectorizer.get_feature_names_out()
        
        for idx, component in enumerate(lda.components_):
            top_indices = component.argsort()[-10:][::-1]
            top_words = [feature_names[i] for i in top_indices]
            topics[f"Topic_{idx}"] = top_words
        
        self.fitted_model = lda
        return topics
    
    def fit_lsa(self, documents, n_topics=10):
        """
        Fit LSA (Latent Semantic Analysis) model.
        
        Args:
            documents: List of preprocessed documents
            n_topics: Number of topics to extract
            
        Returns:
            dict: Topics with top words
        """
        preprocessed = self.preprocess_documents(documents)
        
        # Create TF-IDF matrix
        tfidf = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
        doc_term_matrix = tfidf.fit_transform(preprocessed)
        
        # Fit LSA
        lsa = TruncatedSVD(n_components=n_topics, random_state=42)
        lsa.fit(doc_term_matrix)
        
        # Extract topics
        topics = {}
        feature_names = tfidf.get_feature_names_out()
        
        for idx, component in enumerate(lsa.components_):
            top_indices = component.argsort()[-10:][::-1]
            top_words = [feature_names[i] for i in top_indices]
            topics[f"Topic_{idx}"] = top_words
        
        return topics
    
    def fit_nmf(self, documents, n_topics=10):
        """
        Fit NMF (Non-negative Matrix Factorization) model.
        
        Args:
            documents: List of preprocessed documents
            n_topics: Number of topics to extract
            
        Returns:
            dict: Topics with top words
        """
        preprocessed = self.preprocess_documents(documents)
        
        # Create TF-IDF matrix
        tfidf = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
        doc_term_matrix = tfidf.fit_transform(preprocessed)
        
        # Fit NMF
        nmf = NMF(n_components=n_topics, random_state=42)
        nmf.fit(doc_term_matrix)
        
        # Extract topics
        topics = {}
        feature_names = tfidf.get_feature_names_out()
        
        for idx, component in enumerate(nmf.components_):
            top_indices = component.argsort()[-10:][::-1]
            top_words = [feature_names[i] for i in top_indices]
            topics[f"Topic_{idx}"] = top_words
        
        return topics
    
    def analyze_topics(self, documents, method='lda', n_topics=10):
        """
        Analyze documents and extract topics using specified method.
        
        Args:
            documents: List of documents
            method: 'lda', 'lsa', or 'nmf'
            n_topics: Number of topics
            
        Returns:
            dict: Topics and analysis results
        """
        if method == 'lda':
            topics = self.fit_lda(documents, n_topics)
        elif method == 'lsa':
            topics = self.fit_lsa(documents, n_topics)
        elif method == 'nmf':
            topics = self.fit_nmf(documents, n_topics)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return {
            "method": method,
            "n_topics": n_topics,
            "topics": topics
        }