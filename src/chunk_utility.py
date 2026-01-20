import os

from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter

# Print
def print_chunks(chunks):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    pdf_dir = os.path.join(current_dir, "documents/privacy.pdf")

    doc = DocumentConverter().convert(source=pdf_dir).document

    chunker = HybridChunker()
    chunk_iter = chunker.chunk(dl_doc=doc)

    for i, chunk in enumerate(chunks):
        print(f"=== {i} ===")
        print(f"chunk.text:\n{f'{chunk.text[:300]}…'!r}")

        enriched_text = chunker.contextualize(chunk=chunk)
        print(f"chunker.contextualize(chunk):\n{f'{enriched_text[:300]}…'!r}")
        print()
