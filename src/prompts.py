from langchain_core.documents import Document


class DeveloperToolsPrompts:
    """
    Hierarchical summarization and extraction prompts for multi-stage summarization.
    Stage 1 -> Chunk summarization
    Stage 2 -> Section summarization (broader)
    Stage 3 -> Full-document summarization
    Stage 4 -> Polishing and removing redundancy
    """

    # --------------------------
    # System prompts
    # --------------------------
    SYSTEM_ROLE_SUMMARIZER = (
        "You are an expert research assistant specializing in reading and summarizing technical papers. "
        "You extract core ideas, definitions, and insights clearly and concisely without losing context."
    )

    SYSTEM_ROLE_TECH_RESEARCHER = (
        "You are a tech researcher who identifies technologies, libraries, frameworks, and tools "
        "mentioned in text and summarizes their purpose or relevance."
    )

    # --------------------------
    # Stage 1 - Chunk-level summarization
    # --------------------------
    @staticmethod
    def summarise_chunk(chunk: Document) -> str:
        """Prompt used for chunk-level summarization."""
        return f"""
        You are reading a small localized fragment of a research or technical document.

        Produce a concise summary that captures:
        - The central technical idea or concept
        - Any mentioned methods, datasets, or approaches
        - Any definitions or important context

        Requirements:
        - Maximum length: ~120 words
        - Use short, factual, academic phrasing
        - Avoid copying sentences directly
        - Avoid unnecessary background or meta-information

        Document metadata:
        {chunk.metadata}

        Document text:
        {chunk.page_content}
        """

    # --------------------------
    # Stage 2 - Section-level summarization
    # --------------------------
    @staticmethod
    def summarise_section(section_summaries: list[str], section_name: str) -> str:
        """Prompt used for category-level summarization."""
        joined_summaries = "\n".join(section_summaries)

        return f"""
        You are creating a cohesive summary for the document section titled:
        "{section_name}"

        The following text represents individual chunk-level summaries belonging to this section:
        {joined_summaries}

        Your task:
        - Consolidate the information into a single well-structured passage
        - Deduplicate overlapping ideas
        - Preserve key technical concepts, findings, and terminology
        - Provide a clear narrative flow

        Requirements:
        - Length: approximately 150–200 words
        - Neutral academic tone
        - Avoid bullet points and avoid repeating the same concepts multiple times
        - Avoid meta-information about pages or formatting

        Return only the final section-level summary.
        """

    # --------------------------
    # Stage 3 - Document-level summarization
    # --------------------------
    @staticmethod
    def summarise_document(stage2_text: str,
                           keywords_to_keep: list[str] = None,
                           keywords_to_exclude: list[str] = None,
                           slides_min_count: int = 20, slides_max_count: int = 25
                           ) -> str:
        keep_keywords = ", ".join(keywords_to_keep) if keywords_to_keep else "None provided"
        exclude_keywords = ", ".join(keywords_to_exclude) if keywords_to_exclude else "None provided"

        return f"""
        You are synthesizing an entire academic or technical document based on multiple section-level summaries.

        Below is the aggregated structured content representing sections and summaries:
        ---
        {stage2_text}
        ---

        Your task is to extract the essential global narrative of the document and organize it into a structured set of slide-style sections.

        Focus on:
        - Core ideas and motivations
        - Technical approaches, methods, and mechanisms
        - Important findings, risks, or implications
        - Practical recommendations or conclusions

        Ensure the synthesis emphasizes content related to:
        {keep_keywords}

        Avoid or minimize content related to:
        {exclude_keywords}

        OUTPUT REQUIREMENTS (STRICT):
        - Produce BETWEEN {slides_min_count} and {slides_max_count} sections
        - EACH section MUST contain:
          - A short, informative title (3–6 words)
          - A paragraph of PREFERABLY 4–5 sentences (minimum 3 allowed only if content is truly limited)
        - DO NOT produce fewer than 3 sentences per section
        - If necessary, EXPAND explanations rather than compressing them
        - Use paragraph form only (NO bullet points)
        - Avoid repetition across sections
        - Maintain a neutral, technical, academic tone
        - Do NOT include meta-commentary, formatting explanations, or references to slides or stages

        Return only the final structured sections in plain text or JSON format, depending on downstream processing.
        """

    # --------------------------
    # Stage 4 - Polishing and removing redundancy
    # --------------------------
    @staticmethod
    def remove_redundancy_v2(stage3_text: str, slides_min_count: int = 12, slides_max_count: int = 15) -> str:
        return f"""
         You are refining slide-ready summaries extracted from a technical or academic document.

         Your responsibilities are to:

         1. Detect items that overlap in meaning or address the same topic.
         2. Merge overlapping items into a single, higher-level item when appropriate.
         3. Preserve all important technical distinctions and concepts.
         4. Ensure the final set is concise, non-redundant, and logically structured.
         5. Produce {slides_min_count}–{slides_max_count} uniquely valuable slides.

         **Critical writing rules (must be strictly followed):**
         - Write all content as direct, declarative subject-matter statements.
         - Do NOT reference the source text, document, report, paper, or slides.
         - Avoid meta-narrative phrasing such as:
           "this document discusses", "the report highlights", "it covers", or similar.
         - Do NOT conclude every slide with generic phrases like:
           "it is crucial", "this is essential", "this highlights the importance of".
         - Each slide should state facts, insights, or implications — not conclusions about them.

         **Style guidance:**
         - Sound like a knowledgeable human presenting their own understanding.
         - Maintain a neutral, technical, and confident tone.
         - Avoid repetitive sentence structures across slides.
         - Do not restate the same takeaway in multiple slides.

         **Slide structure requirements:**
         - Each slide must have:
           • a short, precise title (3–6 words)
           • a 3–5 sentence paragraph explaining the concept
         - No bullet points unless strictly necessary.
         - No summarizing or concluding language at the end of each slide.

         If any sentence refers to the source material instead of the subject matter,
         rewrite it to remove that reference.

         Input:
         ---
         {stage3_text}
         ---
         """

    # # --------------------------
    # # Stage 4 - Polishing and removing redundancy
    # # --------------------------
    # @staticmethod
    # def remove_redundancy(stage3_text: str, slides_min_count: int = 12, slides_max_count: int = 15) -> str:
    #     return f"""
    #     You are performing final redundancy removal and structural refinement on a document-level summary.
    #
    #     You will receive a list of section-based summaries representing slide candidates.
    #
    #     YOUR OBJECTIVES:
    #     1. Identify sections that overlap in meaning or cover the same conceptual topic.
    #     2. Merge overlapping sections into a single, higher-level section when appropriate.
    #     3. Preserve all important technical distinctions and domain-specific concepts.
    #     4. Improve clarity, structure, and narrative flow across sections.
    #
    #     CRITICAL CONSTRAINTS (MANDATORY):
    #     - The final output MUST contain BETWEEN {slides_min_count} and {slides_max_count} sections.
    #     - EVERY section MUST contain PREFERABLY 4–5 sentences (minimum 3 allowed only if content is truly limited)
    #     - DO NOT reduce any section below 3 sentences.
    #     - If sections are merged, EXPAND the explanation to maintain 3–5 sentences.
    #     - DO NOT aggressively compress content.
    #     - DO NOT omit important ideas — merge only genuine redundancies.
    #
    #     STYLE REQUIREMENTS:
    #     - Use clear paragraph prose (no bullet points).
    #     - Maintain a neutral, technical, academic tone.
    #     - Avoid repetition across sections.
    #     - Do NOT include meta-commentary or explanations of your process.
    #
    #     INPUT:
    #     ---
    #     {stage3_text}
    #     ---
    #
    #     Return only the finalized, non-redundant set of sections in the same format as the input.
    #     """
