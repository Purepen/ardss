# modules/llm_layer.py
import os, json, logging
from openai import OpenAI
from config import RISK_CATEGORIES, LLM_MODEL, LLM_MAX_TOKENS, LLM_TEMPERATURE, LOG_DIR

os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(filename=os.path.join(LOG_DIR, 'llm_calls.log'),
                    level=logging.INFO, format='%(asctime)s %(message)s')

SYSTEM_PROMPT = """You are an expert Agile project risk analyst.
Classify each retrospective entry using the five-category taxonomy:
schedule | technical | resource | stakeholder | dependency
Respond ONLY with a valid JSON object — no other text."""

USER_PROMPT_TEMPLATE = """Analyse the following retrospective entry.
Entry ID: {entry_id}
Text: \"{text}\"
Step 1: Identify risk signals present.
Step 2: Determine primary risk category from: {categories}.
Step 3: Determine secondary category if applicable (or null).
Step 4: Extract 1-3 short direct quotes supporting the classification.
Step 5: Assign confidence: high | medium | low.
Respond with this exact JSON:
{{
  "entry_id": "{entry_id}",
  "reasoning": "<step-by-step reasoning>",
  "primary_category": "<category>",
  "secondary_category": "<category or null>",
  "confidence": "<high|medium|low>",
  "evidence": ["<excerpt 1>", "<excerpt 2>"]
}}"""

class LLMLayer:
    def __init__(self):
        self.client = OpenAI()  # reads OPENAI_API_KEY from environment

    def classify_entry(self, entry_id: str, text: str) -> dict:
        prompt = USER_PROMPT_TEMPLATE.format(
            entry_id=entry_id, text=text,
            categories=', '.join(RISK_CATEGORIES))
        logging.info('PROMPT | entry=%s', entry_id)
        response = self.client.chat.completions.create(
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
            messages=[{'role': 'system', 'content': SYSTEM_PROMPT},
                      {'role': 'user',   'content': prompt}]
        )
        raw = response.choices[0].message.content.strip()
        logging.info('RESPONSE | entry=%s | raw=%s', entry_id, raw)
        try:
            clean = raw.replace('```json', '').replace('```', '').strip()
            return json.loads(clean)
        except json.JSONDecodeError as exc:
            logging.error('JSON parse error for %s: %s', entry_id, exc)
            return {'entry_id': entry_id, 'reasoning': 'parse_error',
                    'primary_category': 'unclassified',
                    'secondary_category': None, 'confidence': 'low',
                    'evidence': []}

    def classify_corpus(self, analytics_df) -> list:
        return [self.classify_entry(row['entry_id'], row['text'])
                for _, row in analytics_df.iterrows()]
