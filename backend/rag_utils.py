# Core RAG logic for the AuroraStay backend (same logic as evaluated in the notebook)
import os
from langchain_openai import ChatOpenAI

FALLBACK = ("The AuroraStay policy documents provided do not contain enough information to answer this. "
            "Please check the live property profile or escalate to the manager on duty.")


def format_chunk(doc):
    # Render a retrieved chunk with its source information
    m = doc.metadata
    return (f"Source: {m.get('document')} | Section: {m.get('section')} | Chunk {m.get('chunk_id')}\n"
            f"Content:\n{doc.page_content}")


def retrieve_with_scores(query, k=4, vectorstore=None):
    # Return (formatted chunks, source list with distance scores; lower distance = closer match)
    results = vectorstore.similarity_search_with_score(query, k=k)
    chunks = [format_chunk(doc) for doc, _ in results]
    sources = [{"document": doc.metadata.get("document"),
                "section": doc.metadata.get("section"),
                "chunk_id": doc.metadata.get("chunk_id"),
                "distance": round(float(score), 4)} for doc, score in results]
    return chunks, sources


def retrieve(query, k=4, vectorstore=None):
    # Return only the formatted chunks
    return retrieve_with_scores(query, k, vectorstore)[0]


def build_prompt(query, retrieved_chunks):
    # Grounded prompt: answer only from the policy excerpts
    context = "\n\n---\n\n".join(retrieved_chunks)
    return f'''You are the AuroraStay Hotels policy assistant. You help front-desk and reservation
staff answer guest questions using ONLY the internal policy excerpts below.

POLICY EXCERPTS:
{context}

STAFF QUESTION:
{query}

HOW TO ANSWER:
1. Use only facts stated in the excerpts. Do not add outside knowledge or typical hotel practice.
2. Never invent amounts, times, fees, limits, amenities or exceptions.
3. If the question names a property (for example ASH-MIA Brickell), use that property's values.
4. If the answer needs facts from more than one excerpt, combine them into one answer.
5. Keep the conditions that apply (availability, manager approval, "the confirmation controls", tax).
6. Start with the direct answer in one or two sentences, then add only the conditions that matter.
7. Ignore excerpts that are unrelated to the question.
8. If the excerpts do not answer the question, reply exactly: "{FALLBACK}"
9. If excerpts conflict, say so briefly.
10. End with "Source:" followed by the document name(s) you used.

ANSWER:'''


def rag(query, k=4, model_name="gpt-4o-mini", temperature=0.0, top_p=1.0,
        max_tokens=400, vectorstore=None):
    # Retrieve, then generate. Returns (answer, chunks, sources)
    model = ChatOpenAI(
        model=model_name, temperature=temperature, top_p=top_p, max_tokens=max_tokens,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_api_base=os.getenv("OPENAI_API_BASE"),
    )
    chunks, sources = retrieve_with_scores(query, k, vectorstore)
    answer = model.invoke(build_prompt(query, chunks)).content
    return answer, chunks, sources
