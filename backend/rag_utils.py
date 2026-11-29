
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant parent sections from the vector store
def retrieve(query: str, k: int = 4, vectorstore=None) -> list[str]:
    # Search the small child chunks, fetching extra candidates because several children share a parent
    results = vectorstore.similarity_search(query, k=k * 5)

    # Return the parent section of each match, skipping duplicates, until k parents are collected
    parents, seen = [], set()
    for r in results:
        parent = r.metadata.get("parent", r.page_content)
        if parent in seen:
            continue
        seen.add(parent)
        metadata = {"source": r.metadata["source"], "type": r.metadata.get("type", "text")}
        parents.append(f"Content:\n{parent}\n\nMetadata:\n{metadata}")
        if len(parents) == k:
            break
    return parents

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an AI assistant helping AuroraStay Hotels staff answer guest questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use only information explicitly supported by the retrieved policy information.
    2. Do not use outside knowledge, assumptions, or information not present in the retrieved policy information.
    3. Include all relevant information needed to answer the query completely.
    4. Do not omit important conditions, deadlines, fees, exceptions, or property-specific differences.
    5. Focus only on information directly relevant to the user's query.
    6. Do not include unrelated information from the retrieved policy information.
    7. Answer the user's specific question directly and ensure the response addresses what was asked.
    8. Keep the answer concise, clear, and easy to understand.
    9. Do not invent fees, times, deadlines, limits, refund amounts, or policy conditions. Copy numbers exactly as written.
    10. Answer every part of the question that the retrieved policy information supports.
        If only some parts are supported, answer those parts and say which part the documents do not cover.
    11. General policies apply to every property unless a property-specific rule says otherwise.
    12. If the question names a specific property (for example ASH-CHI Loop), find that property's row in the
        property tables and quote its exact values instead of general ranges.
    13. Only if none of the retrieved information is relevant, say:
        "The available policy documents do not contain enough information to answer this question."
        and advise checking the live property profile or contacting the property team.
    14. If the retrieved information conflicts, clearly mention the conflict.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
