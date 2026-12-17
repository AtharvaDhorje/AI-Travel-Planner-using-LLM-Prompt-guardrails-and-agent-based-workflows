"""
Backwards-compatible public facade re-exporting the modular `src.core` engine.
"""

from src.core import *  # noqa: F401,F403
from src.core.guardrails import is_low_quality_field as _is_low_quality_field  # noqa: F401
from src.core.llm import _post_with_retry  # noqa: F401
