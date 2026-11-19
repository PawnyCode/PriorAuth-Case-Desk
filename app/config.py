from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent

class Settings(BaseSettings):

    model_config = SettingsConfigDict(env_prefix="OPSINTEL_", env_file=ROOT / ".env", extra="ignore")

    llm_model: str = "gpt-4.1-mini"
    agent_top_k: int = Field(default=5, ge=1, le=20)
    min_similarity: float = Field(default=0.6, ge=0.0, le=1.0)
    db_path: Path = ROOT / "data" / "review_queue.db"
    log_dir: Path = ROOT / "logs"

    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    langfuse_public_key: str | None = Field(default=None, validation_alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: SecretStr | None = Field(default=None, validation_alias="LANGFUSE_SECRET_KEY")
    langfuse_base_url: str = Field(default="https://cloud.langfuse.com", validation_alias="LANGFUSE_BASE_URL")
    api_key: SecretStr | None = None      # env: OPSINTEL_API_KEY (the env_prefix adds OPSINTEL_)



settings = Settings()