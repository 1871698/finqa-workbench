"""Configuration loader for FinQA workbench.

Loads settings from environment variables and a .env file.
API keys and other secrets should NEVER be hard-coded in source files.
"""
import os
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

from finqa_workbench.paths import ROOT
load_dotenv(ROOT / ".env")


class Settings:
    """Runtime configuration loaded from environment variables."""

    def __init__(self):
        self.api_base_url = os.environ.get("FINQA_API_BASE_URL", "").rstrip("/")
        self.model = os.environ.get("FINQA_MODEL", "")
        self.api_key = os.environ.get("FINQA_API_KEY", "")

    @property
    def is_configured(self) -> bool:
        return all((self.api_base_url, self.model, self.api_key))

    def validate(self) -> None:
        if not self.is_configured:
            raise ValueError(
                "Missing required configuration. Set FINQA_API_BASE_URL, "
                "FINQA_MODEL, and FINQA_API_KEY in the .env file or "
                "environment variables."
            )
        url = urlsplit(self.api_base_url)
        if url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("FINQA_API_BASE_URL must be a clean HTTPS API base URL")


settings = Settings()
