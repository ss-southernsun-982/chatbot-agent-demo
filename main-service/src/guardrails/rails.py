"""NeMo Guardrails integration for input/output validation."""

from pathlib import Path
from typing import Any

from src.core.config import settings
from src.core.logging import get_logger

logger = get_logger(__name__)

_guardrails: Any | None = None


def get_guardrails() -> Any:
    """Return the singleton LLMRails instance, creating it on first call.

    Returns:
        Configured LLMRails instance.

    Raises:
        ImportError: If nemoguardrails is not installed.
    """
    global _guardrails  # noqa: PLW0603
    if _guardrails is None:
        try:
            from nemoguardrails import LLMRails, RailsConfig
        except ImportError:
            msg = "nemoguardrails is not installed. Install it with: pip install nemoguardrails"
            raise ImportError(msg) from None

        raw_path = getattr(settings, "guardrails_config_path", None)
        if raw_path is not None:
            config_path = Path(raw_path)
        else:
            config_path = Path(__file__).parent / "config.yml"
        if not config_path.exists():
            logger.warning(
                "Guardrails config not found at %s, using default config",
                config_path,
            )
            config_path = Path(__file__).parent / "config.yml"

        config = RailsConfig.from_path(str(config_path))
        _guardrails = LLMRails(config)
        logger.info("NeMo Guardrails initialized from %s", config_path)
    return _guardrails


async def check_input(user_message: str) -> tuple[bool, str]:
    """Check if user input passes guardrails.

    Args:
        user_message: The raw user message to validate.

    Returns:
        Tuple of (allowed, reason). If allowed is True, reason is empty.
    """
    try:
        rails = get_guardrails()
        result = await rails.check_input(user_message)
        is_valid = (
            result.get("success", True)
            if isinstance(result, dict)
            else getattr(result, "is_valid", True)
        )  # type: ignore[union-attr]
        reason = ""
        if not is_valid:
            reason = (
                result.get("reason", "Input blocked by guardrails")
                if isinstance(result, dict)
                else getattr(result, "reason", None) or "Input blocked by guardrails"
            )
            logger.warning("Input blocked by guardrails", extra={"reason": reason})
        return is_valid, reason
    except Exception:
        logger.exception("Guardrails input check failed, allowing by default")
        return True, ""


async def check_output(bot_message: str) -> tuple[bool, str]:
    """Check if bot output passes guardrails.

    Args:
        bot_message: The generated bot message to validate.

    Returns:
        Tuple of (allowed, reason). If allowed is True, reason is empty.
    """
    try:
        rails = get_guardrails()
        result = await rails.check_output(bot_message)
        is_valid = (
            result.get("success", True)
            if isinstance(result, dict)
            else getattr(result, "is_valid", True)
        )  # type: ignore[union-attr]
        reason = ""
        if not is_valid:
            reason = (
                result.get("reason", "Output blocked by guardrails")
                if isinstance(result, dict)
                else getattr(result, "reason", None) or "Output blocked by guardrails"
            )
            logger.warning("Output blocked by guardrails", extra={"reason": reason})
        return is_valid, reason
    except Exception:
        logger.exception("Guardrails output check failed, allowing by default")
        return True, ""
