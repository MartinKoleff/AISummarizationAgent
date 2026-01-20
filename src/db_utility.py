import os

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from file_utility import parse_sections_with_metadata, conditional_chunk_docs

def create_vector_store(file_name: str, db_name: str):
    # Define the .txt file directory
    current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    file_path = f"documents/{file_name}"
    txt_dir = os.path.join(current_dir, file_path)

    # Define the persistent directory
    db_dir = os.path.join(current_dir, "db", db_name)

    # Check if the Chroma vector store already exists
    if not os.path.exists(db_dir):
        print("DB directory does not exist. Initializing vector store...")

        # Ensure the text file exists
        if not os.path.exists(txt_dir):
            raise FileNotFoundError(
                f"The file {txt_dir} does not exist. Please check the path."
            )

        # Read .txt file and parse into documents (unprocessed)
        docs = parse_sections_with_metadata(file_name) #TODO: not working

        # Split the document into chunks (processed)
        processed_docs = conditional_chunk_docs(docs)

        # Create embeddings
        print("\n--- Creating embeddings ---")
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small"
        )  # Update to a valid embedding model if needed
        print("\n--- Finished creating embeddings ---")

        # Create the vector store and persist it automatically
        print("\n--- Creating vector store ---")
        db = Chroma.from_documents(
            processed_docs, embeddings, persist_directory=db_dir)
        print("\n--- Finished creating vector store ---")
    else:
        print("Vector store already exists. No need to initialize.")


# Retrieve vector store via agent
def retrieve_vector_store(db_name: str):
    # Define the persistent directory
    current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    db_dir = os.path.join(current_dir, "db", db_name) #TODO: swap DB for different pdfs...

    # Define the embedding model
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # Load the existing vector store with the embedding function
    db = Chroma(persist_directory=db_dir,
                embedding_function=embeddings)

    # Load all documents
    all_docs = db.get()  # returns a dictionary of ids, embeddings, documents, and metadata

    documents = [
        Document(page_content=content, metadata=meta)
        for content, meta in zip(all_docs["documents"], all_docs["metadatas"])
        if content  # skip empty
    ]

    # Example:
    print("\n--- Retrieving vector store ---")
    print(f"Total chunks: {len(documents)}")
    print(f"Example chunk:\n{documents[0].page_content[:300]}...")
    print(f"Metadata:\n{documents[0].metadata}")
    return documents

# ----------UNUSED----------
# print(f"Total chunks: {len(all_docs['documents'])}")  # total number of chunks
# print(f"First chunk: {all_docs['documents'][0]}")  # first chunk text
# print(f"Metadata for first chunk: {all_docs['metadatas'][0]}")  # metadata (page number, topic, etc.)


# # Create embeddings and vector store via ChromaDB
# def create_vector_store():
#     current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#     txt_name = "privacy.txt"
#     file_path = f"documents/{txt_name}"
#     db_dir = os.path.join(current_dir, "db", "chroma_db")
#
#     # Check if the Chroma vector store already exists
#     if not os.path.exists(db_dir):
#         print("DB directory does not exist. Initializing vector store...")
#
#         # Ensure the text file exists
#         if not os.path.exists(file_path):
#             raise FileNotFoundError(
#                 f"\The file {file_path} does not exist. Please check the path."
#             )
#
#         # Read the text content from the file
#         loader = TextLoader(file_path)
#         documents = loader.load()
#
#         # Split the document into chunks
#         text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
#         docs = text_splitter.split_documents(documents)
#
#         # Display information about the split documents
#         print("\n--- Document Chunks Information ---")
#         print(f"Number of document chunks: {len(docs)}")
#         print(f"Sample chunk:\n{docs[0].page_content}\n")
#
#         # Metadata
#         for doc in docs:
#             doc.metadata = {"source": "", "page": "1", "current_section": ""}
#             documents.append(doc)
#
#         # Create embeddings
#         print("\n--- Creating embeddings ---")
#         embeddings = OpenAIEmbeddings(
#             model="text-embedding-3-small"
#         )  # Update to a valid embedding model if needed
#         print("\n--- Finished creating embeddings ---")
#
#         # Create the vector store and persist it automatically
#         print("\n--- Creating vector store ---")
#         db = Chroma.from_documents(
#             docs, embeddings, persist_directory=db_dir)
#         print("\n--- Finished creating vector store ---")
#     else:
#         print("Vector store already exists. No need to initialize.")
