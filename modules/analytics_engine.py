# modules/analytics_engine.py
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from config import (N_CLUSTERS, TFIDF_MAX_FEATURES, TFIDF_NGRAM_RANGE,
                    TFIDF_MIN_DF, KMEANS_RANDOM_STATE, KMEANS_N_INIT,
                    TOP_KEYWORDS_PER_CLUSTER,
                    SENTIMENT_COMPOUND_THRESHOLD_POS,
                    SENTIMENT_COMPOUND_THRESHOLD_NEG)

class AnalyticsEngine:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=TFIDF_MAX_FEATURES, ngram_range=TFIDF_NGRAM_RANGE,
            min_df=TFIDF_MIN_DF, sublinear_tf=True)
        self.kmeans = KMeans(n_clusters=N_CLUSTERS, n_init=KMEANS_N_INIT,
                             random_state=KMEANS_RANDOM_STATE)
        self.sia = SentimentIntensityAnalyzer()
        self.cluster_to_category = {}

    def fit_transform(self, corpus_token_strings: list):
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus_token_strings)
        self.cluster_labels = self.kmeans.fit_predict(self.tfidf_matrix)
        return self.tfidf_matrix

    def get_top_keywords_per_cluster(self) -> dict:
        terms = self.vectorizer.get_feature_names_out()
        centroids = self.kmeans.cluster_centers_
        keywords = {}
        for idx in range(N_CLUSTERS):
            top = centroids[idx].argsort()[::-1][:TOP_KEYWORDS_PER_CLUSTER]
            keywords[idx] = [terms[i] for i in top]
        return keywords
    def map_clusters_to_taxonomy(self, keywords: dict) -> dict:
        seed_terms = {
            'schedule':    {'delay', 'sprint', 'deadline', 'late', 'behind', 
                            'velocity', 'miss', 'deliver', 'behind', 'week'},
            'technical':   {'bug', 'debt', 'refactor', 'test', 'coverage', 
                            'fragile', 'module', 'code', 'architecture', 'deploy'},
            'resource':    {'capacity', 'bandwidth', 'person', 'team', 'burnout', 
                            'skill', 'member', 'senior', 'junior', 'onboard'},
            'stakeholder': {'requirement', 'feedback', 'owner', 'priority', 
                            'unclear', 'client', 'stakeholder', 'business', 'align'},
            'dependency':  {'block', 'wait', 'external', 'service', 'integration', 
                            'depend', 'third', 'party', 'api', 'vendor'}
        }
        mapping = {}
        used = set()
        scores_debug = {}
        for idx, kws in keywords.items():
            kw_tokens = set()
            for kw in kws:
                kw_tokens.update(kw.split())
            scores = {cat: len(kw_tokens & seeds)
                    for cat, seeds in seed_terms.items()
                    if cat not in used}
            scores_debug[idx] = (kws, scores)
            best = max(scores, key=scores.get) if scores else f'cluster_{idx}'
            # Tiebreak: if max score is 0, assign remaining unused category
            if scores and max(scores.values()) == 0:
                remaining = [c for c in seed_terms if c not in used]
                best = remaining[0] if remaining else f'cluster_{idx}'
            mapping[idx] = best
            used.add(best)
        self.cluster_to_category = mapping
        return mapping

    def analyse_sentiment(self, original_text: str) -> dict:
        scores = self.sia.polarity_scores(original_text)
        compound = scores['compound']
        if compound >= SENTIMENT_COMPOUND_THRESHOLD_POS:
            label = 'positive'
        elif compound <= SENTIMENT_COMPOUND_THRESHOLD_NEG:
            label = 'negative'
        else:
            label = 'neutral'
        return {'sentiment_label': label, 'sentiment_compound': round(compound, 4)}

    def run_full_pipeline(self, processed_entries: list) -> pd.DataFrame:
        token_strings = [e['token_str'] for e in processed_entries]
        self.fit_transform(token_strings)
        keywords = self.get_top_keywords_per_cluster()
        mapping = self.map_clusters_to_taxonomy(keywords)
        rows = []
        for i, entry in enumerate(processed_entries):
            idx = int(self.cluster_labels[i])
            sentiment = self.analyse_sentiment(entry['original'])
            rows.append({
                'entry_id':           entry['entry_id'],
                'sprint':             entry['sprint'],
                'text':               entry['original'],
                'token_str':          entry['token_str'],
                'cluster_index':      idx,
                'risk_category':      mapping.get(idx, 'unassigned'),
                'cluster_keywords':   keywords.get(idx, []),
                'sentiment_label':    sentiment['sentiment_label'],
                'sentiment_compound': sentiment['sentiment_compound'],
            })
        return pd.DataFrame(rows)
