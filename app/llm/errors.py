from enum import Enum


class LLMErrorKind(Enum):
    NOT_CONFIGURED = "LLM provider is not configured"
    AUTHORIZATION = "LLM provider authorization failed"
    TIMEOUT = "LLM provider timed out"
    RATE_LIMIT = "LLM provider rate limit or quota exceeded"
    UNAVAILABLE = "LLM provider request failed"
    INVALID_RESPONSE = "LLM provider returned an invalid analysis"


class LLMError(Exception):
    def __init__(self, kind: LLMErrorKind) -> None:
        super().__init__(kind.value)
        self.kind = kind
