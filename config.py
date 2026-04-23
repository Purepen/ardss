# config.py
RISK_CATEGORIES = ['schedule', 'technical', 'resource', 'stakeholder', 'dependency']
N_CLUSTERS = len(RISK_CATEGORIES)  # 5
TFIDF_MAX_FEATURES = 300
TFIDF_NGRAM_RANGE = (1, 2)         # unigrams and bigrams
TFIDF_MIN_DF = 2                   # term must appear in at least 2 docs
KMEANS_RANDOM_STATE = 42
KMEANS_N_INIT = 20
TOP_KEYWORDS_PER_CLUSTER = 8
SENTIMENT_COMPOUND_THRESHOLD_POS = 0.05
SENTIMENT_COMPOUND_THRESHOLD_NEG = -0.05
LLM_MODEL = 'gpt-4o'
LLM_MAX_TOKENS = 600
LLM_TEMPERATURE = 0.1
LOG_DIR = 'logs/'
DATA_RAW_DIR = 'data/raw/'
DATA_PROCESSED_DIR = 'data/processed/'
