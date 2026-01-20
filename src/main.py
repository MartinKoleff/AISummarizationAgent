import asyncio

from dotenv import load_dotenv

from db_utility import create_vector_store, retrieve_vector_store
from ai_utility import AIUtility
from file_utility import parse_pdf_to_txt, save_to_file, parse_json
from models import CategorySummary, ChunkSummary, DocumentSummary

# Load environment variables from .env
load_dotenv()

async def main():
    selected_file = "privacy"
    db_name = "chroma_db_privacy"
    summary_file_name = "privacy_summary-5.txt"
    simplified_file_name = "privacy_summary_simplified-5.txt"
    parse_pdf_to_txt(selected_file)

    create_vector_store(f"{selected_file}.txt", db_name)
    all_docs = retrieve_vector_store(db_name)

    # --- Round 1 - Summarise each chunk in parallel ---
    summarised_chunks: list[ChunkSummary]  = await AIUtility.summarise_chunks_parallel(all_docs)  # all_docs[:5]
    print("\n--- 1st stage summary completed! ---")
    print(summarised_chunks)

    # --- Round 2 - Summarise each category in parallel ---
    summarised_categories: list[CategorySummary] = await AIUtility.summarise_categories_parallel(summarised_chunks)  # all_docs[:5]
    print("\n--- 2nd stage summary completed! ---")
    print(summarised_categories)

    # --- Round 3 - Summarise overall all summaries for the whole PDF file ---
    # UAV's keywords
    # keywords_to_keep = ["IoT", "UAVs", "UAV", "cognitive", "sensors", "integrating"]
    # keywords_to_exclude = ["Abbreviations", "References"]

    # Privacy keywords
    keywords_to_keep = ["Privacy", "Federated", "Learning", "FL", "sensors", "integrating"]
    keywords_to_exclude = ["Conclusion", "Future Work", "References"]

    # Monte Carlo keywords
    # keywords_to_keep = ["Monte Carlo", "Monte", "Carlo", "Algorithm", "Graph", "Coloring", "Experiments", "Result"]
    # keywords_to_exclude = ["Conclusion", "Future Work", "References", "Acknowledgment"]

    # keywords_to_keep = ["Cyber Security", "Cyber", "Security", "Quantum", "Data Protection", "Data", "Protection", "Quantum Computing", "Protect"]
    # keywords_to_exclude = ["Conclusion", "Future Work", "References", "Acknowledgment"]
    summarised_document: DocumentSummary = await AIUtility.summarise_document(summarised_categories, keywords_to_keep,
                                                   keywords_to_exclude, 25, 30)  # all_docs[:5]
    print("\n--- 3rd stage summary completed! ---")
    print(summarised_document)

    print("\n--- Saving summary of the PDF to txt file! ---")
    summarised_document_json = summarised_document.model_dump_json(indent=2)
    print(summarised_document_json)
    save_to_file(summarised_document_json, summary_file_name)

    summarised_pdf_json = DocumentSummary.model_validate(parse_json(summary_file_name)) # for testing -> no ```json``` prefix/suffix file required for json parsing!

    # --- Round 4 - Polishing - Remove redundancy from stage 3 prepared slides ---
    simplified_document = await AIUtility.remove_redundancy_from_pdf(summarised_pdf_json, 15, 20)
    print("\n--- 4th stage redundancy removal completed! ---")
    simplified_document_json = simplified_document.model_dump_json(indent=2)
    print(simplified_document_json)
    save_to_file(simplified_document_json, simplified_file_name)

async def test_stage_4():
    summary_file_name = "monte_carlo_summary.txt"
    simplified_file_name = "monte_carlo_summary_simplified.txt"

    summarised_document_json = DocumentSummary.model_validate(parse_json(summary_file_name)) # for testing -> no ```json``` prefix/suffix file required for json parsing!
    print(f"{summarised_document_json}")

    simplified_document = await AIUtility.remove_redundancy_from_pdf(summarised_document_json, 15, 20)
    print("\n--- 4th stage redundancy removal completed! ---")
    simplified_document_json = simplified_document.model_dump_json(indent=2)
    save_to_file(simplified_document_json, simplified_file_name)

async def test_summarise_chunk():
    selected_file = "MonteCarloGraphColoring"
    db_name = "chroma_db_monte_carlo_agent"
    parse_pdf_to_txt(selected_file)

    create_vector_store(f"{selected_file}.txt", db_name)
    all_docs = retrieve_vector_store(db_name)

    # --- Round 1 - Summarise each chunk in parallel ---
    summarised_chunk = await AIUtility.summarise_chunk(all_docs[0])  # all_docs[:5]
    print("\n--- 1st stage summary completed! ---")
    print(summarised_chunk)


if __name__ == "__main__":
    asyncio.run(main())