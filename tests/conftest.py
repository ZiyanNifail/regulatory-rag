import os

# Run the whole suite offline: hashed embeddings, echo LLM, in-memory store.
os.environ.update({"EMBED_PROVIDER": "hash", "EMBED_DIM": "256", "LLM_PROVIDER": "echo",
                   "VECTOR_STORE": "memory", "RATE_LIMIT_PER_MINUTE": "0"})
