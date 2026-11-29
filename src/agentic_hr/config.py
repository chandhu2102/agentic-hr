"""Central configuration, read from environment variables (and .env if present)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional dependency
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("HR_DATA_DIR", PROJECT_ROOT / "data")))
    db_path: Path = field(default_factory=lambda: Path(os.getenv("HR_DB_PATH", PROJECT_ROOT / "hr.db")))
    # Any model supported by langchain's init_chat_model, e.g.
    #   anthropic:claude-sonnet-5-5   openai:gpt-4.1-mini   ollama:llama3.1
    model: str = field(default_factory=lambda: os.getenv("HR_MODEL", "anthropic:claude-sonnet-5-5"))
    # Only forwarded to the model when HR_TEMPERATURE is set (some models, e.g. newer Claude
    # models, reject a custom temperature).
    temperature: float | None = field(
        default_factory=lambda: float(t) if (t := os.getenv("HR_TEMPERATURE", "").strip()) else None)
    company_name: str = field(default_factory=lambda: os.getenv("HR_COMPANY", "Neckar Robotics GmbH"))
    max_agent_steps: int = field(default_factory=lambda: int(os.getenv("HR_MAX_STEPS", "8")))


settings = Settings()
