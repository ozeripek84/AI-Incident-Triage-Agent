import os

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.5:4b")
LLM_TIMEOUT = 300  # seconds

MAX_LOOKS = 5  # services that the agent may open before it has to name a cause
MAX_REPAIRS = 2  # a diagnosis that does not fit the facts goes back twice
MAX_ACTIONS = 2  # if the second attempt does not help either, a person is called
