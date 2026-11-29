
from langchain_openai import ChatOpenAI
import os
import re
from rank_bm25 import BM25Okapi

# Hybrid retrieval: vector search + keyword (BM25) search over the child chunks

# Keyword index cache: built once per vector store from the chunks stored inside it
_bm25_cache = {}

def _tokenize(text):
    return re.findall(r"[a-z0-9$]+", text.lower())

def _bm25_index(vectorstore):
    key = id(vectorstore)
    if key not in _bm25_cache:
        docs = list(vectorstore.docstore._dict.values())
        bm25 = BM25Okapi([_tokenize(d.page_content) for d in docs])
        # Keep a reference to the vector store so its id is not reused by a new one
        _bm25_cache[key] = (vectorstore, bm25, docs)
    return _bm25_cache[key][1:]


# Retrieve the top-k relevant parent sections from the vector store
def retrieve(query: str, k: int = 4, vectorstore=None) -> list[str]:
    n = k * 5  # Fetch extra candidates because several children share a parent

    # 1. Vector search: matches meaning ("can I bring my dog" -> pet policy)
    vector_hits = vectorstore.similarity_search(query, k=n)

    # 2. Keyword search: matches exact terms such as "Double Queen", "ASH-CHI" or "travel agency"
    bm25, docs = _bm25_index(vectorstore)
    scores = bm25.get_scores(_tokenize(query))
    keyword_hits = [docs[i] for i in sorted(range(len(docs)), key=lambda i: -scores[i])[:n] if scores[i] > 0]

    # 3. Merge by alternating between the two result lists (vector #1, keyword #1, vector #2, ...),
    #    so the best matches of both searches are always included
    ranked = []
    for rank in range(n):
        for hits in (vector_hits, keyword_hits):
            if rank < len(hits):
                ranked.append(hits[rank])

    # 4. Return the parent section of each match, skipping duplicates, until k parents are collected
    parents, seen = [], set()
    for r in ranked:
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

# Split a multi-part question into self-contained sub-questions so every part gets its own retrieval
def decompose_query(query, model) -> list[str]:
    prompt = f"""Split the hotel guest question below into separate, self-contained search questions,
one per line. Keep property names (e.g. ASH-MIA Brickell) and rate names in every line.
If the question asks only one thing, return it unchanged. Return at most 3 lines and nothing else.

Question: {query}"""
    lines = model.invoke(prompt).content.splitlines()

    # Remove list markers such as "1." or "-" that the LLM may add
    sub_queries = [re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line).strip() for line in lines]
    return [q for q in sub_queries if q][:3]


# Retrieve for the original question and each sub-question, then merge the results round-robin
# so that the best section for every part of the question is included within the k limit
def retrieve_multi(queries, k, vectorstore) -> list[str]:
    per_query = [retrieve(query=q, k=k, vectorstore=vectorstore) for q in queries]
    merged = []
    for rank in range(k):
        for chunks in per_query:
            if rank < len(chunks) and chunks[rank] not in merged:
                merged.append(chunks[rank])
    return merged[:k]


# Define the full RAG pipeline: decompose the question, retrieve for every part, then generate
def rag(
    query: str,
    k: int = 4,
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

    # Split the question into sub-questions (the original question is always searched as well)
    queries = list(dict.fromkeys([query] + decompose_query(query, model)))

    # Retrieve relevant parent sections for all parts of the question
    retrieved_chunks = retrieve_multi(queries, k=k, vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
