import asyncio
from collections import defaultdict
from typing import Any, Dict, List
import backoff
import openai

from prompts import DeveloperToolsPrompts
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.documents import Document

from models import ChunkSummary, CategorySummary, DocumentSummary

load_dotenv()

class AIUtility:
    # Shared global model (only initialized once)
    _model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    _semaphore = None
    MAX_CONCURRENCY = 30

    @classmethod
    def get_semaphore(cls):
        if cls._semaphore is None:
            cls._semaphore = asyncio.Semaphore(AIUtility.MAX_CONCURRENCY)
        return cls._semaphore


    # --------------------------
    # Stage 1 - Chunk-level summarization
    # - Summarise a single chunk
    # --------------------------
    @staticmethod
    @backoff.on_exception(backoff.expo, (openai.RateLimitError, openai.APIError, openai.Timeout), max_tries=5)
    async def summarise_chunk(doc: Document) -> ChunkSummary:
        """
        First stage summarising task.
        :return ChunkSummary
        """
        async with AIUtility.get_semaphore():
            print(f"\n--- Summarise doc with id {doc.metadata} ---")

            messages = [
                SystemMessage(content=DeveloperToolsPrompts.SYSTEM_ROLE_SUMMARIZER),
                HumanMessage(content=DeveloperToolsPrompts.summarise_chunk(doc))
            ]
            structured_llm = AIUtility._model.with_structured_output(ChunkSummary)
            summary = await structured_llm.ainvoke(messages)  # aiinvoke runs in parallel!
            return summary


    @staticmethod
    @backoff.on_exception(backoff.expo, (openai.RateLimitError, openai.APIError, openai.Timeout), max_tries=5)
    async def summarise_chunks_parallel(docs: list[Document]) -> list[ChunkSummary]:
        """
        Runs summarisation for all chunks in parallel using asyncio.
        :return list[ChunkSummary]
        """
        print("\n--- Summarise docs in parallel ---")

        # Run all prompts concurrently
        result = await asyncio.gather(
            *(AIUtility.summarise_chunk(doc) for i, doc in enumerate(docs))
        )

        # TODO: optional - save to .txt file?

        print("\n--- Docs summarised successfully! ---")
        print(f"Summaries: {result}")

        return result

    # --------------------------
    # Stage 2 - Section-level summarization
    # - Summarise each category
    # --------------------------
    @staticmethod
    async def summarise_category(self: str, summaries: list[str]) -> CategorySummary:
        """
        2nd stage summarising task.
        :return CategorySummary
        """
        async with AIUtility.get_semaphore():
            messages = [
                SystemMessage(content=DeveloperToolsPrompts.SYSTEM_ROLE_SUMMARIZER),
                HumanMessage(content=DeveloperToolsPrompts.summarise_section(summaries, self)),
            ]

            structured_llm = AIUtility._model.with_structured_output(CategorySummary)
            response = await structured_llm.ainvoke(messages)  # aiinvoke runs in parallel!
            return response

    @staticmethod
    @backoff.on_exception(backoff.expo, (openai.RateLimitError, openai.APIError, openai.Timeout), max_tries=5)
    async def summarise_categories_parallel(summarised_chunks: list[ChunkSummary]) -> list[CategorySummary]:
        category_summary_dict = defaultdict(list)
        for chunk in summarised_chunks:
            try:
                main_section = chunk.doc.metadata.main_section
                category_summary_dict[main_section].append(chunk.summary)
            except AttributeError as e:
                print(f"Chunk is corrupted: {chunk}\n")

        print("\n--- Grouped category summaries ---")
        print(category_summary_dict) #TODO: print better...

        # 2) Prepare async tasks
        tasks = [
            AIUtility.summarise_category(main_section, summaries)
            for main_section, summaries in category_summary_dict.items()
        ]

        # 3) Run them in parallel
        result: list[CategorySummary] = await asyncio.gather(*tasks)
        print("\n--- Categories summarised successfully! ---")

        return result


    # --------------------------
    # Stage 3 - Document-level summarization
    # - Combine all summaries into a document-level one
    # --------------------------
    def format_stage2_response(self: List[CategorySummary]) -> str:
        """
        Accepts the raw response from stage 2 LLM response.
        Returns a nicely formatted text block suitable for passing into stage-3 prompts.
        :return: str
        """
        output = []

        for category_summary in self:
            output.append(f"## {category_summary.main_section}\n")
            output.append(f"### Section Summary:\n{category_summary.main_section_summary}\n")
            output.append("### Chunk Summaries:")
            for chunk_summary in category_summary.all_docs_summaries:
                output.append(f"- {chunk_summary}")
            output.append("\n")

        final_output = "\n".join(output)
        print(f"\n--- Formatted text for Stage 3: {final_output}---")
        return final_output

    @staticmethod
    @backoff.on_exception(backoff.expo, (openai.RateLimitError, openai.APIError, openai.Timeout), max_tries=5)
    async def summarise_document(all_summaries: List[CategorySummary], keywords_to_keep: list[str] = None,
                            keywords_to_exclude: list[str] = None, slides_min_count: int = 25,
                            slides_max_count: int = 30) -> DocumentSummary:
        """
        3rd stage summarising task.
        :return DocumentSummary
        """
        async with AIUtility.get_semaphore():
            print("\n--- Summarise entire document ---")
            formatted_text = AIUtility.format_stage2_response(all_summaries)

            messages = [
                SystemMessage(content=DeveloperToolsPrompts.SYSTEM_ROLE_SUMMARIZER),
                HumanMessage(content=DeveloperToolsPrompts.summarise_document(formatted_text, keywords_to_keep,
                                                                            keywords_to_exclude, slides_min_count,
                                                                            slides_max_count))
            ]

            structured_llm = AIUtility._model.with_structured_output(DocumentSummary)
            summary = structured_llm.invoke(messages)
            print("\n--- Whole document summarised successfully! ---")
        return summary

    # --------------------------
    # Stage 4 - Polishing and removing redundancy
    # - remove repetition and simplify the end result
    # --------------------------
    @staticmethod
    def format_stage3_response(self: DocumentSummary) -> str:
        """
        Accepts stage3_list which should be a list of {"title": "...", "content": "..."} dicts.
        Returns a nicely formatted text block suitable for passing into stage-4 prompts.
        """
        output_lines = []
        for i, slide in enumerate(self.slides, start=1):
            title = slide.title
            content = slide.content
            output_lines.append(f"### Section {i} Title:\n{title}\n")
            output_lines.append(f"### Section {i} Summary:\n{content}\n")
            output_lines.append("\n")

        final_output = "\n".join(output_lines).strip()
        print(f"\n--- Formatted text for Stage 4: {final_output} ---")
        return final_output

    @staticmethod
    @backoff.on_exception(backoff.expo, (openai.RateLimitError, openai.APIError, openai.Timeout), max_tries=5)
    async def remove_redundancy_from_pdf(stage3_output: DocumentSummary, slides_min_count: int = 15,
                                         slides_max_count: int = 20) -> DocumentSummary:
        async with AIUtility.get_semaphore():
            print("\n--- Remove redundancies from prepared data from stage 3 ---")
            formatted_text = AIUtility.format_stage3_response(stage3_output)

            messages = [
                SystemMessage(content=DeveloperToolsPrompts.SYSTEM_ROLE_SUMMARIZER),
                HumanMessage(content=DeveloperToolsPrompts.remove_redundancy_v2(formatted_text, slides_min_count,
                                                                             slides_max_count)),
            ]

            structured_llm = AIUtility._model.with_structured_output(DocumentSummary)
            summary = structured_llm.invoke(messages)
            print("\n--- Whole document simplified successfully - redundancies removed! ---")

        return summary
