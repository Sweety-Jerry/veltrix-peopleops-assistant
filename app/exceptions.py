"""Domain exceptions for Veltrix PeopleOps Assistant."""

from __future__ import annotations


class VeltrixError(Exception):
    """Base exception for application errors."""


class BadRequestError(VeltrixError):
    """Raised when the HTTP request payload is invalid (HTTP 400)."""


class UnauthorizedEmployeeError(VeltrixError):
    """Raised when X-Employee-Id is missing or unknown (HTTP 401)."""


class SessionOwnershipError(VeltrixError):
    """Raised when a session is accessed by a different employee (HTTP 403)."""


class ServiceNotReadyError(VeltrixError):
    """Raised when service ingestion has not completed (HTTP 503)."""


class TokenBudgetExceededError(VeltrixError):
    """Raised when corpus token budget enforcement cannot fit content safely."""


class ToolValidationError(VeltrixError):
    """Raised when tool arguments fail server-side validation."""


class ToolAccessDeniedError(VeltrixError):
    """Raised when an employee lacks permission to run a tool on the target."""


class LLMProviderError(VeltrixError):
    """Raised when an LLM call fails or returns an unusable response."""


class LLMRateLimitError(LLMProviderError):
    """Raised when the active LLM provider hits rate limits or quota exhaustion."""
