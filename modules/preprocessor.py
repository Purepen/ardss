# modules/preprocessor.py
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('vader_lexicon', quiet=True)

class PreprocessingPipeline:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        negations = {'no', 'not', 'nor', 'never', 'neither',
                     'cannot', "won't", "don't", "didn't",
                     "couldn't", "shouldn't", "wouldn't"}
        self.stop_words -= negations
        self.lemmatizer = WordNetLemmatizer()

    def _clean_text(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r'[^a-z\s]', ' ', text)
        return re.sub(r'\s+', ' ', text).strip()

    def process_entry(self, raw_text: str) -> dict:
        cleaned = self._clean_text(raw_text)
        tokens = word_tokenize(cleaned)
        tokens = [t for t in tokens if t not in self.stop_words and len(t) > 2]
        tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
        return {'original': raw_text, 'cleaned': cleaned,
                'tokens': tokens, 'token_str': ' '.join(tokens)}

    def process_corpus(self, entries: list) -> list:
        return [{**entry, **self.process_entry(entry['text'])} for entry in entries]

    def save_processed(self, processed_entries: list, output_path: str) -> None:
        """Save tokenised and lemmatised corpus to data/processed/ as JSON."""
        import json, os
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        saveable = []
        for entry in processed_entries:
            saveable.append({
                'entry_id':  entry['entry_id'],
                'sprint':    entry['sprint'],
                'original':  entry['original'],
                'cleaned':   entry['cleaned'],
                'tokens':    entry['tokens'],
                'token_str': entry['token_str'],
            })
        with open(output_path, 'w') as f:
            json.dump(saveable, f, indent=2)
