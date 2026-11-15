from app.bm25 import BM25Index
from app.embeddings import EmbeddingIndex
from app.loader import load_chunks
from app.tokenizer import tokenize
from dotenv import load_dotenv
from openai import OpenAI


MODEL = "gpt-4.1-mini"

load_dotenv()
client = OpenAI()

response = client.chat.completions.create(
    model=MODEL,
    messages=[
        {"role": "user", "content": "In one sentence, what is a Medicare Advantage reconsideration?"}
    ],
)

print(response.choices[0].message.content)
print()
print("tokens in:", response.usage.prompt_tokens, " tokens out:", response.usage.completion_tokens)

