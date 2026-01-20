import json
import os
import re
from docling.document_converter import DocumentConverter
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter


def save_to_file(data: str, file_name: str):
    current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # src/.../documents
    file_path = f"documents/{file_name}"
    txt_dir = os.path.join(current_dir, file_path)

    try:
        with open(f"{txt_dir}", "x", encoding="utf-8") as f:
            f.write(data.strip())
        print("File saved successfully!")
    except FileExistsError:
        print(f"{file_path} already exists, exclusive creation aborted.")


# Parse .pdf file to .txt
# TODO: You may have to manually edit the .txt file so that the headlines are accurate...
def parse_pdf_to_txt(pdf_name: str):
    """
    Example for desired title structure:
    ## 1. Title
    ### 1.1. Title
    #### 1.1.1. Subtitle
    ##### 1.1.1.1. Subtitle

    :param pdf_name:
    :return: str
    """
    current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # src/.../documents
    pdf_dir = os.path.join(current_dir, f"documents/{pdf_name}.pdf")

    txt_name = f"{pdf_name}.txt"
    file_path = f"documents/{txt_name}"
    txt_dir = os.path.join(current_dir, file_path)
    if not os.path.exists(txt_dir):
        print("PDF is not parsed. Parsing to .txt...")
        converter = DocumentConverter()  # TODO: subtitle sections need ### and bullet points ####...
        doc = converter.convert(pdf_dir).document

        # Extract to .txt
        save_to_file(doc.export_to_markdown(), txt_name)
    else:
        print("PDF file already exists.")


# Parse .txt file to json
def parse_json(file_name: str):
    current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    file_path = f"documents/{file_name}"
    txt_dir = os.path.join(current_dir, file_path)

    if os.path.exists(txt_dir):
        with open(txt_dir, "r", encoding="utf-8") as f:
            text = f.read()
        text = json.loads(text)
        return text
    else:
        print("Text file not found.")
        return ""


def parse_sections_with_metadata(file_name: str):
    """
    Reads a text file and splits it into sections based on markdown-style headers (##).
    Adds metadata like section title and page number (placeholder for now).
    """
    current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # src/.../documents
    file_path = f"documents/{file_name}"
    txt_dir = os.path.join(current_dir, file_path)

    with open(txt_dir, "r", encoding="utf-8") as f:
        lines = f.readlines()

    all_docs = []
    current_main = "Unknown"  # ## 1 Title
    current_sub = None  # ### 1.1 Subtitle
    current_text = []

    for line in lines:
        line_strip = line.strip()

        # Detect main section
        main_match = re.match(r"^(?P<prefix>#{1,2})\s+(?P<number>\d+.)\s+(?P<title>.*)$", line_strip)
        if main_match:
            # Save previous chunk
            if current_text:
                all_docs.append(
                    Document(
                        page_content="".join(current_text).strip(),
                        metadata={
                            "main_section": current_main,
                            "sub_section": current_sub,
                            "page": None,  # TODO: wire with docling lib...
                            "source": file_name
                        },
                    )
                )
                current_text = []

            current_main = main_match.group(2).strip() + " " + main_match.group(3).strip()  # 1 Title
            current_sub = None
            continue

        # Detect sub-section
        sub_match = re.match(r"^(?P<prefix>#{3,4})\s+(?P<number>\d+(?:\.\d+){0,2}\.)\s+(?P<title>.*)$", line_strip)
        if sub_match:
            # Save previous chunk
            if current_text:
                all_docs.append(
                    Document(
                        page_content="".join(current_text).strip(),
                        metadata={
                            "main_section": current_main,
                            "sub_section": current_sub,
                            "page": None,
                            "source": file_name
                        },
                    )
                )
                current_text = []

            current_sub = sub_match.group(2) + " " + sub_match.group(3)  # 1.1 Subtitle
            continue

        # Otherwise, accumulate text
        current_text.append(line)

    # Add last chunk (needed due to the for loop not inclusive)
    if current_text:
        all_docs.append(
            Document(
                page_content="".join(current_text).strip(),
                metadata={
                    "main_section": current_main,
                    "sub_section": current_sub,
                    "page": None,
                    "source": file_name
                },
            )
        )

    print(f"Created {len(all_docs)} hierarchical chunks.")
    return all_docs


def conditional_chunk_docs(docs, chunk_size=1000, chunk_overlap=100):
    """
    Split documents only if their text length exceeds `chunk_size`.
    Preserves metadata for each new chunk.
    """
    print("\n--- Processing chunks ---")
    text_splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    processed_docs = []

    for doc in docs:
        text_length = len(doc.page_content.split())  # measure by word count (approx tokens)

        if text_length > chunk_size:
            # Split this document further
            sub_docs = text_splitter.split_documents([doc])

            # Preserve metadata for all chunks
            for sub_doc in sub_docs:
                sub_doc.metadata.update(doc.metadata)
                processed_docs.append(sub_doc)

        else:
            # Keep the original document
            processed_docs.append(doc)

    print(f"✅ Processed {len(processed_docs)} final chunks (from {len(docs)} original sections).")
    return processed_docs

# r"^(?P<prefix>#{1,4})\s+(?P<number>\d+(?:\.\d+)*)\s+(?P<title>.*)$" -> works for both title and subtitle (## 1 Title | ### 1.1 Subtitle)
