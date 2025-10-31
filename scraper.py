import praw
import pandas as pd
import json
import time
from datetime import datetime
from typing import List, Dict, Optional, Tuple, Union
import re
import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print("Warning: sentence-transformers not installed. Install with: pip install sentence-transformers")
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    from nltk.stem import WordNetLemmatizer
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False
    print("Warning: NLTK not installed. Install with: pip install nltk")


class CancerFatigueScraper:
    """Scraper for cancer-related fatigue posts from Reddit with advanced NLP filtering."""
    
    # Reference texts for semantic similarity matching
    FATIGUE_REFERENCE_TEXTS = [
        "I am experiencing severe fatigue and tiredness from cancer treatment",
        "Cancer treatment side effects include extreme exhaustion and lack of energy",
        "Feeling very tired and weak after chemotherapy and radiation",
        "Cancer-related fatigue is debilitating and affects daily activities",
        "Physical and mental exhaustion from cancer diagnosis and treatment",
        "Chronic fatigue syndrome symptoms after cancer therapy",
        "Feeling drained and lethargic due to cancer treatment side effects",
        "Cancer fatigue management strategies and coping mechanisms",
        "Extreme tiredness and weakness during cancer treatment",
        "Fatigue severity scale and cancer-related exhaustion assessment"
    ]
    
    # Cancer-related subreddits from the referenced post
    CANCER_SUBREDDITS = [
        'cancer',
        'BileDuctCancer',
        'BrainCancer',
        'BreastCancer',
        'BladderCancer',
        'CervicalCancer',
        'ColonCancer',
        'ChildhoodCancerSupport',
        'ChronicLymphocyticLeukemia',
        'EndometrialCancer',
        'EwingsSarcoma',
        'GallbladderCancer',
        'Glioblastoma',
        'Glioma',
        'HeadandNeckCancer',
        'HodgkinsLymphoma',
        'KidneyCancer',
        'Leukemia',
        'LungCancer',
        'LungCancerSupport',
        'Lymphoma',
        'Melanoma',
        'MDS',
        'MPN',
        'MultipleMyeloma',
        'Neuroendocrine',
        'NonSmallCellLungCancer',
        'OvarianCancer',
        'Osteosarcoma',
        'PancreaticCancer',
        'PolycythemiaVera',
        'ProstateCancer',
        'RectalCancer',
        'Sarcoma',
        'SoftTissueSarcoma',
        'StomachCancer',
        'TesticularCancer',
        'ThyroidCancer',
        'TeenageCancerSupport',
        'FamilySupport',
        'MtFTransBreastCancerSupport',
        'Stage4Cancer',
        'CancerCaregivers',
        'TheCancerPatient',
        'FemaleSupportGroup',
        'BRCA'
    ]
    
    # Fatigue-related keywords (expanded)
    FATIGUE_KEYWORDS = [
        'fatigue', 'tired', 'exhausted', 'weary', 'weak', 'lethargic',
        'energy', 'tiredness', 'exhaustion', 'worn out', 'drained',
        'sluggish', 'wiped out', 'zapped', 'burned out', 'depleted',
        'debilitating', 'incapacitating', 'overwhelming', 'unrelenting',
        'chronic fatigue', 'extreme fatigue', 'severe fatigue',
        'lack of energy', 'low energy', 'no energy', 'energy levels',
        'physical exhaustion', 'mental exhaustion', 'body fatigue'
    ]
    
    # Cancer treatment keywords (to ensure cancer context)
    CANCER_CONTEXT_KEYWORDS = [
        'chemotherapy', 'chemo', 'radiation', 'radiotherapy', 'treatment',
        'cancer', 'tumor', 'oncology', 'diagnosis', 'prognosis',
        'surgery', 'biopsy', 'metastasis', 'remission', 'recurrence',
        'side effects', 'symptoms', 'medication', 'drugs', 'therapy'
    ]
    
    def __init__(self, client_id: str, client_secret: str, user_agent: str,
                 username: str = None, password: str = None,
                 use_semantic_similarity: bool = True,
                 similarity_threshold: float = 0.3,
                 use_tfidf: bool = True,
                 min_relevance_score: float = 0.5):
        """
        Initialize the Reddit scraper with NLP capabilities.
        
        Args:
            client_id: Reddit API client ID
            client_secret: Reddit API client secret
            user_agent: User agent string (e.g., 'FatigueResearchBot/1.0')
            username: Reddit username (optional, for authenticated access)
            password: Reddit password (optional, for authenticated access)
            use_semantic_similarity: Whether to use semantic similarity for filtering
            similarity_threshold: Minimum cosine similarity score (0-1)
            use_tfidf: Whether to use TF-IDF for keyword relevance scoring
            min_relevance_score: Minimum combined relevance score (0-1)
        """
        self.reddit = praw.Reddit(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent,
            username=username,
            password=password
        )
        self.scraped_data = []
        
        # NLP settings
        self.use_semantic_similarity = use_semantic_similarity and SENTENCE_TRANSFORMERS_AVAILABLE
        self.similarity_threshold = similarity_threshold
        self.use_tfidf = use_tfidf
        self.min_relevance_score = min_relevance_score
        
        # Initialize NLP models
        self.sentence_model = None
        self.tfidf_vectorizer = None
        self.reference_embeddings = None
        self.stop_words = set()
        self.lemmatizer = None
        
        self._initialize_nlp_models()
    
    def _initialize_nlp_models(self):
        """Initialize NLP models for text processing."""
        # Initialize sentence transformer for semantic similarity
        if self.use_semantic_similarity:
            try:
                print("Loading sentence transformer model...")
                # Using a lightweight model suitable for medical text
                self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
                # Pre-compute embeddings for reference texts
                self.reference_embeddings = self.sentence_model.encode(
                    self.FATIGUE_REFERENCE_TEXTS,
                    convert_to_tensor=False
                )
                print("Sentence transformer model loaded successfully.")
            except Exception as e:
                print(f"Warning: Could not load sentence transformer: {e}")
                print("Falling back to keyword-based filtering.")
                self.use_semantic_similarity = False
        
        # Initialize TF-IDF vectorizer
        if self.use_tfidf:
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=1000,
                stop_words='english',
                ngram_range=(1, 2),
                min_df=1,
                max_df=0.95
            )
            # Fit on reference texts
            all_texts = self.FATIGUE_REFERENCE_TEXTS + [' '.join(self.FATIGUE_KEYWORDS)]
            self.tfidf_vectorizer.fit(all_texts)
        
        # Initialize NLTK components
        if NLTK_AVAILABLE:
            try:
                nltk.download('punkt', quiet=True)
                nltk.download('stopwords', quiet=True)
                nltk.download('wordnet', quiet=True)
                self.stop_words = set(stopwords.words('english'))
                self.lemmatizer = WordNetLemmatizer()
            except Exception as e:
                print(f"Warning: NLTK setup incomplete: {e}")
                self.stop_words = set()
                self.lemmatizer = None
        
    def preprocess_text(self, text: str) -> str:
        """
        Preprocess text for NLP analysis.
        
        Args:
            text: Raw text to preprocess
            
        Returns:
            Preprocessed text
        """
        if not text:
            return ""
        
        # Remove URLs
        text = re.sub(r'http\S+|www\.\S+', '', text)
        # Remove Reddit markdown links
        text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
        # Remove special characters but keep spaces and basic punctuation
        text = re.sub(r'[^\w\s\.\?\!]', ' ', text)
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        # Lowercase
        text = text.lower().strip()
        
        return text
    
    def compute_semantic_similarity(self, text: str) -> float:
        """
        Compute semantic similarity score between text and reference fatigue texts.
        
        Args:
            text: Text to analyze
            
        Returns:
            Maximum similarity score (0-1)
        """
        if not self.use_semantic_similarity or not self.sentence_model:
            return 0.0
        
        try:
            text_embedding = self.sentence_model.encode(
                [text],
                convert_to_tensor=False
            )
            similarities = cosine_similarity(text_embedding, self.reference_embeddings)[0]
            return float(np.max(similarities))
        except Exception as e:
            print(f"Error computing semantic similarity: {e}")
            return 0.0
    
    def compute_tfidf_relevance(self, text: str) -> float:
        """
        Compute TF-IDF based relevance score.
        
        Args:
            text: Text to analyze
            
        Returns:
            Relevance score (0-1)
        """
        if not self.use_tfidf or not self.tfidf_vectorizer:
            return 0.0
        
        try:
            text_tfidf = self.tfidf_vectorizer.transform([text])
            # Compute similarity with reference texts
            reference_tfidf = self.tfidf_vectorizer.transform(self.FATIGUE_REFERENCE_TEXTS)
            similarities = cosine_similarity(text_tfidf, reference_tfidf)[0]
            return float(np.max(similarities))
        except Exception as e:
            print(f"Error computing TF-IDF relevance: {e}")
            return 0.0
    
    def compute_keyword_score(self, text: str) -> Tuple[float, float]:
        """
        Compute keyword-based scores for fatigue and cancer context.
        
        Args:
            text: Text to analyze
            
        Returns:
            Tuple of (fatigue_keyword_score, cancer_context_score)
        """
        if not text:
            return (0.0, 0.0)
        
        text_lower = text.lower()
        words = text_lower.split()
        
        # Fatigue keyword score
        fatigue_matches = sum(1 for keyword in self.FATIGUE_KEYWORDS 
                             if keyword in text_lower)
        fatigue_score = min(fatigue_matches / len(self.FATIGUE_KEYWORDS) * 3, 1.0)
        
        # Cancer context score (ensures it's cancer-related)
        cancer_matches = sum(1 for keyword in self.CANCER_CONTEXT_KEYWORDS 
                            if keyword in text_lower)
        cancer_score = min(cancer_matches / max(len(self.CANCER_CONTEXT_KEYWORDS), 1) * 2, 1.0)
        
        return (fatigue_score, cancer_score)
    
    def is_fatigue_related(self, text: str, return_score: bool = False) -> Union[bool, Tuple[bool, Dict]]:
        """
        Check if text is fatigue-related using multiple NLP techniques.
        
        Args:
            text: Text to check
            return_score: Whether to return detailed score breakdown
            
        Returns:
            True if text is fatigue-related, or (bool, score_dict) if return_score=True
        """
        if not text or len(text.strip()) < 10:
            if return_score:
                return False, {'relevance_score': 0.0}
            return False
        
        preprocessed_text = self.preprocess_text(text)
        
        # Compute various scores
        fatigue_keyword_score, cancer_context_score = self.compute_keyword_score(preprocessed_text)
        semantic_score = self.compute_semantic_similarity(preprocessed_text) if self.use_semantic_similarity else 0.0
        tfidf_score = self.compute_tfidf_relevance(preprocessed_text) if self.use_tfidf else 0.0
        
        # Weighted combination of scores
        # Ensure cancer context is present (minimum threshold)
        if cancer_context_score < 0.1:
            if return_score:
                return False, {
                    'relevance_score': 0.0,
                    'fatigue_keyword_score': fatigue_keyword_score,
                    'cancer_context_score': cancer_context_score,
                    'semantic_score': semantic_score,
                    'tfidf_score': tfidf_score
                }
            return False
        
        # Combine scores with weights
        weights = {
            'fatigue_keyword': 0.3,
            'semantic': 0.4,
            'tfidf': 0.2,
            'cancer_context': 0.1
        }
        
        relevance_score = (
            weights['fatigue_keyword'] * fatigue_keyword_score +
            weights['semantic'] * semantic_score +
            weights['tfidf'] * tfidf_score +
            weights['cancer_context'] * cancer_context_score
        )
        
        # Normalize by semantic similarity if available
        if self.use_semantic_similarity and semantic_score > 0:
            relevance_score = (relevance_score + semantic_score) / 2
        
        is_relevant = relevance_score >= self.min_relevance_score
        
        if return_score:
            return is_relevant, {
                'relevance_score': relevance_score,
                'fatigue_keyword_score': fatigue_keyword_score,
                'cancer_context_score': cancer_context_score,
                'semantic_score': semantic_score,
                'tfidf_score': tfidf_score
            }
        
        return is_relevant
    
    def scrape_subreddit(self, subreddit_name: str, limit: int = 1000,
                        include_comments: bool = True, min_comments: int = 0) -> List[Dict]:
        """
        Scrape posts from a subreddit.
        
        Args:
            subreddit_name: Name of the subreddit to scrape
            limit: Maximum number of posts to scrape
            include_comments: Whether to include comments in the data
            min_comments: Minimum number of comments a post should have
            
        Returns:
            List of dictionaries containing post data
        """
        print(f"Scraping r/{subreddit_name}...")
        
        try:
            subreddit = self.reddit.subreddit(subreddit_name)
            posts_data = []
            
            # Scrape from multiple sorting methods to get diverse data
            post_sources = [
                ('hot', subreddit.hot(limit=limit//3)),
                ('new', subreddit.new(limit=limit//3)),
                ('top', subreddit.top(limit=limit//3, time_filter='all'))
            ]
            
            seen_ids = set()
            
            for source_name, posts in post_sources:
                for post in posts:
                    # Skip if already seen
                    if post.id in seen_ids:
                        continue
                    seen_ids.add(post.id)
                    
                    # Check if post has minimum comments
                    if post.num_comments < min_comments:
                        continue
                    
                    # Check if post is fatigue-related with NLP scoring
                    post_text = f"{post.title} {post.selftext}"
                    is_relevant, relevance_scores = self.is_fatigue_related(post_text, return_score=True)
                    
                    if not is_relevant:
                        continue
                    
                    post_data = {
                        'post_id': post.id,
                        'subreddit': subreddit_name,
                        'title': post.title,
                        'selftext': post.selftext,
                        'author': str(post.author) if post.author else '[deleted]',
                        'created_utc': datetime.fromtimestamp(post.created_utc).isoformat(),
                        'score': post.score,
                        'upvote_ratio': post.upvote_ratio,
                        'num_comments': post.num_comments,
                        'url': post.url,
                        'permalink': f"https://reddit.com{post.permalink}",
                        'source': source_name,
                        'is_self': post.is_self,
                        'over_18': post.over_18,
                        'locked': post.locked,
                        # NLP relevance scores
                        'relevance_score': relevance_scores['relevance_score'],
                        'fatigue_keyword_score': relevance_scores['fatigue_keyword_score'],
                        'cancer_context_score': relevance_scores['cancer_context_score'],
                        'semantic_score': relevance_scores['semantic_score'],
                        'tfidf_score': relevance_scores['tfidf_score'],
                        'comments': []
                    }
                    
                    # Scrape comments if requested
                    if include_comments:
                        post_data['comments'] = self.scrape_comments(post, max_comments=50)
                    
                    posts_data.append(post_data)
                    
                    # Rate limiting - be respectful
                    time.sleep(0.5)
                    
                    print(f"  Found fatigue-related post: {post.title[:50]}...")
            
            print(f"  Scraped {len(posts_data)} fatigue-related posts from r/{subreddit_name}")
            return posts_data
            
        except Exception as e:
            print(f"  Error scraping r/{subreddit_name}: {str(e)}")
            return []
    
    def scrape_comments(self, post, max_comments: int = 50) -> List[Dict]:
        """
        Scrape comments from a post.
        
        Args:
            post: PRAW submission object
            max_comments: Maximum number of comments to scrape
            
        Returns:
            List of dictionaries containing comment data
        """
        comments_data = []
        
        try:
            post.comments.replace_more(limit=0)  # Remove 'more comments' placeholders
            
            for comment in post.comments.list()[:max_comments]:
                if isinstance(comment, praw.models.MoreComments):
                    continue
                
                # Check if comment is fatigue-related with NLP scoring
                is_relevant, relevance_scores = self.is_fatigue_related(comment.body, return_score=True)
                
                if not is_relevant:
                    continue
                
                comment_data = {
                    'comment_id': comment.id,
                    'author': str(comment.author) if comment.author else '[deleted]',
                    'body': comment.body,
                    'created_utc': datetime.fromtimestamp(comment.created_utc).isoformat(),
                    'score': comment.score,
                    'is_submitter': comment.is_submitter,
                    'parent_id': comment.parent_id,
                    # NLP relevance scores
                    'relevance_score': relevance_scores['relevance_score'],
                    'fatigue_keyword_score': relevance_scores['fatigue_keyword_score'],
                    'cancer_context_score': relevance_scores['cancer_context_score'],
                    'semantic_score': relevance_scores['semantic_score'],
                    'tfidf_score': relevance_scores['tfidf_score']
                }
                
                comments_data.append(comment_data)
        
        except Exception as e:
            print(f"    Error scraping comments: {str(e)}")
        
        return comments_data
    
    def scrape_all(self, limit_per_subreddit: int = 1000,
                   include_comments: bool = True,
                   min_comments: int = 0,
                   filter_fatigue: bool = True) -> List[Dict]:
        """
        Scrape all cancer subreddits.
        
        Args:
            limit_per_subreddit: Maximum posts to scrape per subreddit
            include_comments: Whether to include comments
            min_comments: Minimum comments per post
            filter_fatigue: Whether to filter for fatigue-related posts only
            
        Returns:
            List of all scraped posts
        """
        all_posts = []
        
        for subreddit in self.CANCER_SUBREDDITS:
            posts = self.scrape_subreddit(
                subreddit,
                limit=limit_per_subreddit,
                include_comments=include_comments,
                min_comments=min_comments
            )
            all_posts.extend(posts)
            
            # Rate limiting between subreddits
            time.sleep(2)
        
        self.scraped_data = all_posts
        return all_posts
    
    def save_to_csv(self, filename: str = 'cancer_fatigue_data.csv'):
        """
        Save scraped data to CSV file.
        
        Args:
            filename: Output CSV filename
        """
        if not self.scraped_data:
            print("No data to save.")
            return
        
        # Flatten data for CSV
        rows = []
        for post in self.scraped_data:
            base_row = {
                'post_id': post['post_id'],
                'subreddit': post['subreddit'],
                'title': post['title'],
                'selftext': post['selftext'],
                'post_author': post['author'],
                'post_created_utc': post['created_utc'],
                'post_score': post['score'],
                'upvote_ratio': post['upvote_ratio'],
                'num_comments': post['num_comments'],
                'url': post['url'],
                'permalink': post['permalink'],
                'source': post['source'],
                'is_self': post['is_self'],
                'over_18': post['over_18'],
                'locked': post['locked']
            }
            
            # Add NLP scores to base row
            base_row.update({
                'relevance_score': post.get('relevance_score', 0.0),
                'fatigue_keyword_score': post.get('fatigue_keyword_score', 0.0),
                'cancer_context_score': post.get('cancer_context_score', 0.0),
                'semantic_score': post.get('semantic_score', 0.0),
                'tfidf_score': post.get('tfidf_score', 0.0)
            })
            
            # If no comments, save post alone
            if not post['comments']:
                rows.append(base_row)
            else:
                # Save post with each comment as a separate row
                for comment in post['comments']:
                    row = base_row.copy()
                    row.update({
                        'comment_id': comment['comment_id'],
                        'comment_author': comment['author'],
                        'comment_body': comment['body'],
                        'comment_created_utc': comment['created_utc'],
                        'comment_score': comment['score'],
                        'is_submitter': comment['is_submitter'],
                        'parent_id': comment['parent_id'],
                        'comment_relevance_score': comment.get('relevance_score', 0.0),
                        'comment_fatigue_keyword_score': comment.get('fatigue_keyword_score', 0.0),
                        'comment_cancer_context_score': comment.get('cancer_context_score', 0.0),
                        'comment_semantic_score': comment.get('semantic_score', 0.0),
                        'comment_tfidf_score': comment.get('tfidf_score', 0.0)
                    })
                    rows.append(row)
        
        df = pd.DataFrame(rows)
        df.to_csv(filename, index=False)
        print(f"Saved {len(rows)} rows to {filename}")
    
    def save_to_json(self, filename: str = 'cancer_fatigue_data.json'):
        """
        Save scraped data to JSON file.
        
        Args:
            filename: Output JSON filename
        """
        if not self.scraped_data:
            print("No data to save.")
            return
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.scraped_data, f, indent=2, ensure_ascii=False)
        
        print(f"Saved {len(self.scraped_data)} posts to {filename}")


def main():
    """Main function to run the scraper."""
    # Load credentials from environment variables or config file
    import os
    
    client_id = os.getenv('REDDIT_CLIENT_ID')
    client_secret = os.getenv('REDDIT_CLIENT_SECRET')
    user_agent = os.getenv('REDDIT_USER_AGENT', 'FatigueResearchBot/1.0')
    username = os.getenv('REDDIT_USERNAME')
    password = os.getenv('REDDIT_PASSWORD')
    
    # Or load from config.json if it exists
    if os.path.exists('config.json'):
        with open('config.json', 'r') as f:
            config = json.load(f)
            client_id = client_id or config.get('client_id')
            client_secret = client_secret or config.get('client_secret')
            user_agent = user_agent or config.get('user_agent', 'FatigueResearchBot/1.0')
            username = username or config.get('username')
            password = password or config.get('password')
    
    if not client_id or not client_secret:
        print("Error: Reddit API credentials not found!")
        print("Please set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET environment variables")
        print("or create a config.json file with your credentials.")
        return
    
    # Initialize scraper with NLP settings
    scraper = CancerFatigueScraper(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent,
        username=username,
        password=password,
        use_semantic_similarity=True,  # Use semantic similarity for better filtering
        similarity_threshold=0.3,      # Minimum similarity score
        use_tfidf=True,                # Use TF-IDF for keyword relevance
        min_relevance_score=0.5        # Minimum combined relevance score (0-1)
    )
    
    # Scrape all subreddits
    print("Starting scraping process...")
    print(f"Targeting {len(scraper.CANCER_SUBREDDITS)} subreddits")
    print("Using advanced NLP filtering:")
    print(f"  - Semantic similarity: {scraper.use_semantic_similarity}")
    print(f"  - TF-IDF scoring: {scraper.use_tfidf}")
    print(f"  - Minimum relevance score: {scraper.min_relevance_score}")
    print("-" * 60)
    
    scraper.scrape_all(
        limit_per_subreddit=1000,  # Adjust as needed
        include_comments=True,
        min_comments=0,  # Set to 0 to include all posts, or higher to filter
        filter_fatigue=True
    )
    
    # Save results
    print("\nSaving results...")
    scraper.save_to_csv('cancer_fatigue_data.csv')
    scraper.save_to_json('cancer_fatigue_data.json')
    
    print(f"\nScraping complete! Found {len(scraper.scraped_data)} fatigue-related posts.")


if __name__ == '__main__':
    main()

