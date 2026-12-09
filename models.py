from typing import Annotated
from pydantic import BaseModel, field_validator, Field
class ConnectionError(Exception):
    pass
class StatusError(Exception):
    def __init__(self, code):
        self.code=code
class NoChunks(Exception):
    pass
class Question(BaseModel):
    question: Annotated[str, Field(..., min_length=10, max_length=1000)]
    min_score: Annotated[float, Field(..., gt=0)]
    top_k: Annotated[int, Field(3, gt=0, lt=10)]
    @field_validator("question", mode="before")
    @classmethod
    def strip_question(cls, value):
        if isinstance(value, str):
            return value.strip()
        return value
class QuestionResponse(BaseModel):
    sources: list[str]
    pages: list[int]
    snippet: str
    latency_ms: float
