# Reddit Cancer Fatigue Scraper

A Python scraper for collecting cancer-related fatigue posts from Reddit subreddits for machine learning and NLP analysis.

## Overview

This scraper collects posts and comments from r/cancer and related cancer subreddits that mention fatigue-related keywords. The data is saved in CSV and JSON formats for easy analysis with pandas, scikit-learn, and NLP libraries.

## Features

- **Advanced NLP Filtering**: Uses multiple NLP techniques to identify relevant posts:
  - **Semantic Similarity**: Uses sentence transformers to find posts semantically similar to fatigue-related content
  - **TF-IDF Scoring**: Computes relevance scores based on term frequency-inverse document frequency
  - **Keyword Matching**: Enhanced keyword-based scoring with expanded fatigue vocabulary
  - **Cancer Context Verification**: Ensures posts are cancer-related, not just general fatigue
- Scrapes 47+ cancer-related subreddits
- Multi-signal relevance scoring combines all NLP techniques
- Collects post metadata (upvotes, dates, authors, etc.) **plus NLP relevance scores**
- Includes comments for richer context
- Saves data in both CSV and JSON formats with detailed relevance metrics
- Respects Reddit API rate limits
- Handles errors gracefully

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: The scraper uses `sentence-transformers` for semantic similarity. On first run, it will download a pre-trained model (~80MB). This is a one-time download.

### 2. Create Reddit API Application

1. Go to https://www.reddit.com/prefs/apps
2. Click "create another app..." or "create app"
3. Choose "script" as the application type
4. Note your `client_id` (under the app name) and `client_secret`

### 3. Configure Credentials

**Option A: Using config.json (Recommended)**

1. Copy `config.json.example` to `config.json`:
   ```bash
   cp config.json.example config.json
   ```

2. Edit `config.json` and add your Reddit API credentials:
   ```json
   {
     "client_id": "your_client_id_here",
     "client_secret": "your_client_secret_here",
     "user_agent": "FatigueResearchBot/1.0",
     "username": "your_reddit_username",
     "password": "your_reddit_password"
   }
   ```

**Option B: Using Environment Variables**

```bash
export REDDIT_CLIENT_ID="your_client_id"
export REDDIT_CLIENT_SECRET="your_client_secret"
export REDDIT_USER_AGENT="FatigueResearchBot/1.0"
export REDDIT_USERNAME="your_username"
export REDDIT_PASSWORD="your_password"
```

Note: Username and password are optional but recommended for higher rate limits.

## Usage

### Basic Usage

```bash
python scraper.py
```

This will:
- Load NLP models (sentence transformer, TF-IDF vectorizer)
- Scrape all cancer subreddits listed in the code
- Filter posts using advanced NLP techniques (semantic similarity, TF-IDF, keyword matching)
- Score each post's relevance to cancer fatigue
- Save results to `cancer_fatigue_data.csv` and `cancer_fatigue_data.json`

### Customizing NLP Settings

You can adjust the NLP filtering behavior in `scraper.py`:

```python
# In the main() function, adjust these parameters:
scraper = CancerFatigueScraper(
    client_id=client_id,
    client_secret=client_secret,
    user_agent=user_agent,
    username=username,
    password=password,
    use_semantic_similarity=True,  # Enable/disable semantic similarity
    similarity_threshold=0.3,      # Minimum semantic similarity (0-1)
    use_tfidf=True,                # Enable/disable TF-IDF scoring
    min_relevance_score=0.5        # Minimum combined relevance score (0-1)
)

# Adjust scraping parameters:
scraper.scrape_all(
    limit_per_subreddit=1000,  # Posts per subreddit
    include_comments=True,      # Include comments
    min_comments=0,             # Minimum comments per post
    filter_fatigue=True         # Filter for fatigue-related content
)
```

**Relevance Score Tuning**:
- Lower `min_relevance_score` (e.g., 0.3) = More posts, potentially less relevant
- Higher `min_relevance_score` (e.g., 0.7) = Fewer posts, but more relevant
- Default: 0.5 balances precision and recall

### Using as a Module

```python
from scraper import CancerFatigueScraper

scraper = CancerFatigueScraper(
    client_id='your_client_id',
    client_secret='your_client_secret',
    user_agent='FatigueResearchBot/1.0'
)

# Scrape specific subreddit
posts = scraper.scrape_subreddit('cancer', limit=500)

# Save results
scraper.save_to_csv('output.csv')
scraper.save_to_json('output.json')
```

## Output Format

### CSV Format

The CSV file contains flattened data with one row per post-comment pair:
- Post metadata: `post_id`, `subreddit`, `title`, `selftext`, `post_author`, etc.
- **NLP Scores**: `relevance_score`, `fatigue_keyword_score`, `cancer_context_score`, `semantic_score`, `tfidf_score`
- Comment metadata: `comment_id`, `comment_body`, `comment_author`, `comment_score`, etc.
- **Comment NLP Scores**: `comment_relevance_score`, `comment_fatigue_keyword_score`, etc.

**Relevance Score Breakdown**:
- `relevance_score`: Combined weighted score (0-1), higher = more relevant
- `fatigue_keyword_score`: Keyword matching score (0-1)
- `cancer_context_score`: Cancer-related keyword score (0-1)
- `semantic_score`: Semantic similarity to reference texts (0-1)
- `tfidf_score`: TF-IDF based relevance (0-1)

### JSON Format

The JSON file contains structured nested data:
```json
[
  {
    "post_id": "...",
    "subreddit": "cancer",
    "title": "...",
    "selftext": "...",
    "comments": [
      {
        "comment_id": "...",
        "body": "...",
        "score": 5
      }
    ]
  }
]
```

## NLP Techniques Used

### 1. Semantic Similarity
- Uses `sentence-transformers` with the `all-MiniLM-L6-v2` model
- Compares post text against 10 reference fatigue-related texts
- Captures semantic meaning beyond exact keyword matches
- Example: "I'm completely drained from chemo" matches "extreme exhaustion from cancer treatment"

### 2. TF-IDF Scoring
- Computes term frequency-inverse document frequency
- Identifies important fatigue-related terms in context
- Uses n-grams (1-2 words) to capture phrases like "chronic fatigue"

### 3. Keyword Matching
- Expanded fatigue keyword vocabulary:
  - fatigue, tired, exhausted, weary, weak, lethargic
  - energy, tiredness, exhaustion, worn out, drained
  - sluggish, wiped out, zapped, burned out, depleted
  - debilitating, incapacitating, overwhelming, unrelenting
  - chronic fatigue, extreme fatigue, severe fatigue
  - lack of energy, low energy, physical exhaustion, mental exhaustion

### 4. Cancer Context Verification
- Ensures posts mention cancer-related terms:
  - chemotherapy, chemo, radiation, treatment, cancer, tumor
  - diagnosis, surgery, side effects, symptoms, medication
- Prevents false positives from general fatigue discussions

### Combined Scoring
All techniques are combined with weighted averaging:
- Semantic similarity: 40% weight
- Fatigue keywords: 30% weight
- TF-IDF: 20% weight
- Cancer context: 10% weight

You can modify the `FATIGUE_KEYWORDS`, `CANCER_CONTEXT_KEYWORDS`, and `FATIGUE_REFERENCE_TEXTS` lists in `scraper.py` to customize filtering.

## Rate Limiting

The scraper includes built-in delays to respect Reddit's API rate limits:
- 0.5 seconds between posts
- 2 seconds between subreddits

If you encounter rate limit errors, increase these delays.

## Data Usage

This scraper is designed for educational/research purposes. Please:
- Respect Reddit's Terms of Service
- Consider user privacy when sharing results
- Attribute data appropriately
- Don't use for commercial purposes without permission

## Troubleshooting

### "Invalid credentials" error
- Double-check your `client_id` and `client_secret`
- Make sure you're using the correct Reddit account credentials

### Rate limit errors
- Increase delays in the code
- Use authenticated access (username/password)
- Reduce `limit_per_subreddit`

### No posts found
- Some subreddits may be private or have no fatigue-related posts
- Try reducing `min_comments` threshold
- Check if subreddit names are correct

## Automated Daily Scraping with GitHub Actions

The repository includes a GitHub Actions workflow that runs the scraper daily automatically.

### Setup GitHub Actions

1. **Add GitHub Secrets**:
   - Go to your repository on GitHub
   - Navigate to **Settings** → **Secrets and variables** → **Actions**
   - Click **New repository secret** and add the following secrets:
     - `REDDIT_CLIENT_ID`: Your Reddit API client ID
     - `REDDIT_CLIENT_SECRET`: Your Reddit API client secret
     - `REDDIT_USER_AGENT`: Your user agent (e.g., `FatigueResearchBot/1.0`)
     - `REDDIT_USERNAME`: Your Reddit username (optional, recommended)
     - `REDDIT_PASSWORD`: Your Reddit password (optional, recommended)

2. **Enable Workflow**:
   - The workflow file is already in `.github/workflows/daily-scrape.yml`
   - It runs daily at 2 AM UTC (adjust the cron schedule if needed)
   - You can also trigger it manually via the **Actions** tab → **Daily Cancer Fatigue Scraper** → **Run workflow**

3. **Schedule Customization**:
   Edit `.github/workflows/daily-scrape.yml` to change the schedule:
   ```yaml
   schedule:
     # Run daily at 2 AM UTC
     - cron: '0 2 * * *'
     # Or run every 12 hours:
     # - cron: '0 */12 * * *'
   ```
   Cron format: `minute hour day-of-month month day-of-week`

4. **Data Storage**:
   - Scraped data is saved as **GitHub Actions artifacts** (retained for 90 days)
   - Download from the **Actions** tab → Select a workflow run → **Artifacts**
   - Optionally, the workflow commits timestamped data files to the repository
   - Files are named with timestamps: `cancer_fatigue_data_YYYYMMDD_HHMMSS.csv/json`

### Workflow Features

- ✅ Runs automatically on schedule
- ✅ Can be triggered manually
- ✅ Saves timestamped data files
- ✅ Uploads data as artifacts (90-day retention)
- ✅ Handles errors gracefully (continues on partial failures)
- ✅ Optional: Commits data back to repository

### Monitoring Workflow Runs

- Check the **Actions** tab in your GitHub repository
- View logs for each run to see scraping progress
- Download artifacts containing the scraped data
- Check workflow status (success/failure)

### Troubleshooting GitHub Actions

**Workflow fails immediately**:
- Check that all required secrets are set correctly
- Verify Reddit API credentials are valid

**No data in artifacts**:
- Check workflow logs for errors
- Verify Reddit API rate limits aren't exceeded
- Ensure subreddits are accessible

**Workflow times out**:
- Reduce `limit_per_subreddit` in `scraper.py` main function
- Increase timeout in workflow file (default: 6 hours)

## Next Steps for ML/NLP Analysis

The scraped data can be used for:
1. **Linear/Logistic Regression**: Predict fatigue severity from post features
2. **NLP Analysis**: Sentiment analysis, topic modeling, keyword extraction
3. **Text Classification**: Classify posts by fatigue type or severity

Example preprocessing:
```python
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_csv('cancer_fatigue_data.csv')
# Combine title and text
df['text'] = df['title'] + ' ' + df['selftext'].fillna('')

# Vectorize for ML
vectorizer = TfidfVectorizer(max_features=1000)
X = vectorizer.fit_transform(df['text'])
```

## License

This project is for educational/research purposes only.

