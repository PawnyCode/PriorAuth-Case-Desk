from typing import Literal

from pydantic import BaseModel, Field

DocType = Literal["regulation_summary", "sop", "operational_guide"]


class Document(BaseModel):
    doc_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    doc_type: DocType
    source: str = Field(min_length=1)
    content: str


class Chunk(BaseModel):
    chunk_id: str = Field(min_length=1)
    doc_id: str
    doc_title: str
    doc_type: DocType                      # NEW: copied from the parent Document
    section: str
    text: str = Field(min_length=1)
    metadata: dict[str, str] = {}


    @property
    def citation(self) -> str:
        return f"{self.doc_title} > {self.section}"
