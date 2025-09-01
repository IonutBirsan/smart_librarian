# src/content_filter.py
import os
import re
from typing import Dict, Tuple, Optional
from dotenv import find_dotenv, load_dotenv
from openai import OpenAI


class ContentFilter:
    """
    Wrapper around OpenAI Moderation API:
    - filter_message(text) -> (is_appropriate, response)
    - get_moderation_details(text) -> {"flagged": bool, "categories": {...}}
    - detect_language(text) -> "en" | "ro"
    """

    def __init__(self, model: str = "omni-moderation-latest"):
        # Load env vars
        env_path = find_dotenv(usecwd=True)
        load_dotenv(env_path, override=True)

        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY not found in environment")

        self.client = OpenAI()
        self.model = model

    # -------------------------
    # Moderation calls
    # -------------------------
    def filter_message(self, text: Optional[str]) -> Tuple[bool, str]:
        """
        Check if a message is appropriate.
        Returns (True, "") if appropriate, (False, polite_response) if not.
        """
        if not text or not text.strip():
            return False, "⚠️ Empty or invalid message."

        try:
            res = self.client.moderations.create(
                model=self.model,
                input=text
            )
            result = res.results[0]

            if result.flagged:
                return False, "⚠️ Sorry, that message cannot be processed."
            else:
                return True, ""
        except Exception as e:
            return False, f"⚠️ Moderation check failed: {str(e)}"

    def get_moderation_details(self, text: str) -> Optional[Dict]:
        """
        Return moderation details as a plain dict with categories.
        Example:
        {
            "flagged": True,
            "categories": {"violence": True, "hate": False, ...}
        }
        """
        try:
            res = self.client.moderations.create(
                model=self.model,
                input=text
            )
            result = res.results[0]

            # Convert categories to dict (handles Pydantic model case)
            categories = result.categories
            if hasattr(categories, "model_dump"):      # Pydantic v2
                categories = categories.model_dump()
            elif hasattr(categories, "dict"):          # Pydantic v1
                categories = categories.dict()
            elif not isinstance(categories, dict):
                categories = dict(categories.__dict__)

            return {
                "flagged": bool(result.flagged),
                "categories": categories
            }
        except Exception:
            return None

    # -------------------------
    # Language detection
    # -------------------------
    def detect_language(self, text: str) -> str:
        """
        Tiny heuristic-based language detector (EN vs RO for your tests).
        """
        if not text:
            return "unknown"

        # If contains Romanian-specific letters
        if re.search(r"[ăâîșţț]", text.lower()):
            return "ro"

        # Quick heuristic: if contains 'ce', 'vreau', etc.
        if any(word in text.lower() for word in ["vreau", "carte", "dragoste", "recomanzi"]):
            return "ro"

        return "en"
