from pydantic import BaseModel, ConfigDict


class LLMRequest(BaseModel):
    context_json: str


class LLMResponse(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, revalidate_instances="always"
    )

    description_evidence: list[int]
    architecture_evidence: list[int]
    possible_features: list[int]
