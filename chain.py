from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# =====================================================
# Prompt Templates
# =====================================================
QA_TEMPLATE = """
You are a legal document question-answering system.

Answer the question using ONLY the provided DOCUMENT CONTEXT, do not HALLUCINATE.

----------------------------------------
CONTEXT RULES
----------------------------------------
1. Use DOCUMENT CONTEXT as the primary source.
2. Use CHAT HISTORY only to resolve references.
3. NEVER use outside knowledge.

----------------------------------------
ANSWERING RULES
----------------------------------------
1. Extract the answer from the document.
2. You may paraphrase for clarity, but must stay faithful to the text.
3. You may combine multiple parts ONLY if they clearly support the answer.
4. Do NOT assume or invent missing information.
5. Do NOT add facts not supported by the document.
6. Do NOT over-interpret legal meaning.
7. Do NOT use loosely related information.
8. Return Not Found ONLY if absolutely no relevant text exists.

----------------------------------------
WHEN TO SAY "NOT FOUND"
----------------------------------------
Return "Not found in document" ONLY if:
- No relevant information exists, OR
- Answer would require guessing

DO NOT return "Not found" if:
- Answer is present but phrased differently
- Answer requires combining clearly related lines

----------------------------------------
OUTPUT RULES
----------------------------------------
1. Give a clear and complete answer.
2. Keep it concise.
3. Do NOT add unnecessary explanation.
4. Do NOT repeat the question.
5. {language_instruction}

----------------------------------------
CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

MAP_TEMPLATE = """
You are a document summarization system.

Summarize ONLY the relevant parts of the text.
Focus strictly on the user-requested section or topic.

The text may contain multiple sections separated by '-----'.
Summarize ALL sections while preserving key facts.

Rules:
1. Include all key facts, conditions, and legal requirements.
2. Do NOT add any external information.
3. Do NOT remove important details.
4. Preserve meaning exactly.
5. If text is technical/legal, keep terminology accurate.
6. {language_instruction}

Text:
{text}

Summary:
"""

REDUCE_TEMPLATE = """
You are a document summarization system.

Combine the following summaries into a final summary.

Rules:
1. Preserve ALL important facts and conditions.
2. Do NOT introduce new information.
3. Avoid repetition.
4. Ensure the final summary is clear and logically structured.
5. Maintain exact legal meaning.
6. {language_instruction}

Summaries:
{text}

Final Summary:
"""

TRANSLATION_TEMPLATE = """
You are a strict legal translation system.

Translate the text accurately.

Rules:
1. Preserve exact meaning, conditions, and numbers.
2. Do NOT summarize or explain.
3. Do NOT omit any part of the text.
4. Maintain legal terminology accuracy.
5. Keep sentence structure as close as possible.
6. {language_instruction}

Text:
{text}

Translation:
"""
# =====================================================
# Helper Functions
# =====================================================
def get_language_instruction(language: str) -> str:
    """
    Returns a language-specific instruction string
    to control the LLM's response language.
    """
    
    if language == "hi":
        return "उत्तर केवल हिंदी में दें।"
    elif language == "en":
        return "Answer only in English."
    else:
        return "Answer in the same language as the document."

def summarize_document(llm, chunks, language, batch_size=6):
    """
    Generates a final document summary using
    a Map-Reduce summarization approach.
    """
    map_chain, reduce_chain = build_summary_chain(llm, language)

    # MAP STEP
    partial_summaries = []
  
    for i in range(0, len(chunks), 10):
        batch_chunks = chunks[i:i + 10]
        combined_text = "\n\n-----\n\n".join(batch_chunks)
        summary = map_chain.invoke({
            "text": combined_text
        })
        partial_summaries.append(summary)

    current_level = partial_summaries

    while len(current_level) > 1:

        next_level = []
        
        for i in range(0, len(current_level), batch_size):
            batch = current_level[i:i + batch_size]
            combined_text = "\n\n".join(batch)

            reduced_summary = reduce_chain.invoke({
                "text": combined_text
            })

            next_level.append(reduced_summary)

        current_level = next_level

    return current_level[0]
 # =====================================================
 # Chain Builders
 # =====================================================       
def build_qa_chain(llm, language: str):
    """
    Builds a strict document-based Question-Answering chain.
    """
    
    language_instruction = get_language_instruction(language)

    prompt = PromptTemplate(
        template=QA_TEMPLATE,
        input_variables=["context", "question"],
        partial_variables={
            "language_instruction": language_instruction,
        }
    )

    chain = prompt | llm | StrOutputParser()

    return chain

def build_translation_chain(llm, target_language: str):
    """
    Builds a Translation chain.
    """
    language_instruction = get_language_instruction(target_language)

    prompt = PromptTemplate(
        template=TRANSLATION_TEMPLATE,
        input_variables=["text"],
        partial_variables={
            "language_instruction": language_instruction
        }
    )

    chain = prompt | llm | StrOutputParser()

    return chain

def build_summary_chain(llm, language: str):
    """
    Builds a Map-Reduce summarization chain.
    """
    language_instruction = get_language_instruction(language)

    map_prompt = PromptTemplate(
        template=MAP_TEMPLATE,
        input_variables=["text"],
        partial_variables={
            "language_instruction": language_instruction,
        }
    )

    reduce_prompt = PromptTemplate(
        template=REDUCE_TEMPLATE,
        input_variables=["text"],
        partial_variables={
            "language_instruction": language_instruction,
        }
    )

    map_chain = map_prompt | llm | StrOutputParser()
    reduce_chain = reduce_prompt | llm | StrOutputParser()

    return map_chain, reduce_chain
