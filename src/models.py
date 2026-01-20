from typing import List, Dict

from pydantic import BaseModel, Field


# --------------------------
# Stage 1 - Chunk-level summarization
# --------------------------
class ChunkMetadata(BaseModel):
    main_section: str | None = None
    sub_section: str | None = None
    source: str | None = None


class ChunkDocument(BaseModel):
    metadata: ChunkMetadata
    page_content: str


class ChunkSummary(BaseModel):
    """Represents the Stage 1 result structure."""
    summary: str = Field(
        description="Bullet-point summary of the extracted chunk",
        min_length=10
    )
    doc: ChunkDocument


# --------------------------
# Stage 2 - Section/Category-level summarization
# --------------------------
class CategorySummary(BaseModel):
    """Represents the Stage 2 result structure."""
    main_section: str
    main_section_summary: str
    all_docs_summaries: List[ChunkSummary]

# class AllCategoriesSummary(BaseModel):
#     categories: Dict[str, list[CategorySummary]]


# --------------------------
# Stage 3 - Document-level summarization
# Stage 4 - Polishing and removing redundancy
# --------------------------
class SlideSummary(BaseModel):
    title: str
    content: str


class DocumentSummary(BaseModel):
    """Represents the Stage 3 and Stage 4 result structure."""
    slides: List[SlideSummary]
