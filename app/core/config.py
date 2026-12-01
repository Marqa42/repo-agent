from pydantic import Field, PositiveFloat, PositiveInt, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="REPOAGENT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    app_name: str = "RepoAgent AI"
    api_requests_per_minute: int = Field(default=30, ge=1, le=10000)
    api_max_concurrent_operations: int = Field(default=2, ge=1, le=64)
    scan_timeout_seconds: PositiveInt = 60
    scan_max_bytes: PositiveInt = 100 * 1024 * 1024
    scan_max_files: PositiveInt = 10_000
    openai_api_key: SecretStr | None = Field(
        default=None, validation_alias="OPENAI_API_KEY"
    )
    llm_model: str = Field(default="gpt-4.1-mini", min_length=1)
    llm_timeout: PositiveFloat = Field(default=30, allow_inf_nan=False)
    llm_max_output_tokens: PositiveInt = 600
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    agent_max_iterations: int = Field(default=8, ge=1, le=32)
    agent_max_tool_calls: int = Field(default=16, ge=1, le=128)
    agent_timeout_seconds: PositiveFloat = Field(default=90, allow_inf_nan=False)
    agent_max_result_bytes: int = Field(default=4096, ge=256, le=32768)
    agent_max_context_bytes: int = Field(default=131072, ge=256, le=1048576)
