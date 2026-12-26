
import os
import re
import json
import pickle
import uuid
import torch
import faiss
import numpy as np
import psycopg
import requests

from pathlib import Path
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
API_URL = "http://127.0.0.1:8000/chat"

def load_retrieval_artifacts(artifact_dir):
    loaded_index = faiss.read_index(
        f"{artifact_dir}/faiss_index.bin"
    )

    with open(f"{artifact_dir}/bm25.pkl", "rb") as f:
        loaded_bm25 = pickle.load(f)

    with open(f"{artifact_dir}/chunks.json", "r", encoding="utf-8") as f:
        loaded_chunks = json.load(f)

    assert len(loaded_chunks) == loaded_index.ntotal == loaded_bm25.corpus_size

    return loaded_index, loaded_bm25, loaded_chunks


def load_models():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    model.eval()

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL_ID,
        device="cpu"
    )

    return model, tokenizer, embedding_model


def retrieve(question, k=3):

    question_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )

    scores, indices = index.search(
        question_embedding.astype('float32'), k
    )

    results = []

    for i in indices[0]:
        results.append(chunks[i])

    return results


def bm25_retrieve(question, k=3):

    query_tokens = preprocess(question)

    scores = bm25.get_scores(query_tokens)

    indices = np.argsort(scores)[::-1][:k]

    results = []

    for i in indices:
        results.append(chunks[i])

    return results


def rrf(semantic_results, keyword_results, c=60):

    scores = {}

    for i, j in enumerate(semantic_results, start=1): # here, this contains retrieve(question, k=3)

        chunk_id = (j['source'], j['text'])

        #print(chunk_id) # contains a list with a dict inside
        
        scores[chunk_id] = 1 / (c + i)
        #print(scores)

    for i, j in enumerate(keyword_results, start=1): # here, this contains bm25_retrieve(question, k=3)

        chunk_id = (j['source'], j['text'])

        if chunk_id in scores:
            scores[chunk_id] += 1 / (c + i)

        else:
            scores[chunk_id] = 1 / (c + i)

    return scores


def hybrid_retrieve(question, k=3):

    semantic_results = retrieve(question, k)

    keyword_results = bm25_retrieve(question, k)

    scores = rrf(semantic_results, keyword_results)

    ranked_results = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    results = []

    for chunk_id, score in ranked_results[:k]:

        results.append({
            "source": chunk_id[0],
            "text": chunk_id[1]
        })

    return results


def generate_answer(messages):

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=800,
        do_sample=False
    )

    answer = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )

    return answer


def decompose_query(question):

    messages = [
        {
            "role": "system",
            "content": """You are a retrieval query decomposition assistant.

Rules:
1. Break complex questions into a maximum of three subquestions.
2. Preserve exact technical terms and abbreviations.
3. Keep each subquestion short and focused on one concept.
4. Avoid adding unnecessary words or concepts.
5. If the question is simple, return it unchanged.
6. Return only questions, one per line.
7. Do not answer, number or explain the questions.
8. Every subquestion must be independently understandable.
   Never use ambiguous references such as "they", "it" or "these".
9. Do not introduce new assumptions or relationships
   that are not present in the original question.

Example:
Input: How does autoregressive language modelling work with greedy decoding and KV caching?

Output:
What is autoregressive language modelling?
What is greedy decoding?
What is KV caching?"""
        },
        {
            "role": "user",
            "content": question
        }
    ]

    return generate_answer(messages)


def decomposed_retrieve(question, k=2):

    response = decompose_query(question)

    sub_questions = [
        q.strip() for q in response.splitlines()
        if q.strip()
    ][:3]

    if len(sub_questions) <= 1:
        return hybrid_retrieve(question, k=3), [question]

    all_results = []
    seen = set()

    for q in sub_questions:

        results = hybrid_retrieve(q, k=k)

        for item in results:

            chunk_id = (item["source"], item["text"])

            if chunk_id not in seen:

                all_results.append(item)
                seen.add(chunk_id)

    return all_results, sub_questions


def relevance_gate(question, threshold=0.25):

    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )

    scores, indices = index.search(query_embedding, 1)

    similarity = float(scores[0][0])

    return similarity >= threshold, similarity


def rag_answer(question, method="hybrid"):

    # Relevance gate
    accepted, similarity = relevance_gate(question)

    if not accepted:
        return (
            "Answer:\nInsufficient information in the lectures."
            "\n\nSources:\nNone.",
            []
        )

    sub_questions = [question]

    if method == "faiss":
        results = retrieve(question, k=3)

    elif method == "hybrid":
        results = hybrid_retrieve(question, k=3)

    elif method == "decomposed":
        results, sub_questions = decomposed_retrieve(question)

    else:
        raise ValueError("Invalid retrieval method")

    context = ""

    for i in results:
        context += "Source: " + i["source"] + "\n"
        context += i["text"] + "\n\n"

    outline = ""

    for idx, q in enumerate(sub_questions, start=1):
        outline += f"{idx}. {q}\n"

    messages = [
        {
            "role": "system",
            "content": """You are StudyMate AI, an academic tutor.

Follow these rules:

1. Answer using only the provided lecture context.
2. Explain concepts clearly and accurately.
3. Do not invent information.
4. If the context is insufficient, say so.
5. Include the lecture filenames supporting your answer.
6. Do not use pretrained knowledge to fill missing information.
7. Related information is not sufficient evidence.
8. If the context does not directly support the answer,
   respond with "Insufficient information in the lectures."
9. If the answer is unsupported, write "Sources: None."
10. Address every subquestion in the answer outline.
11. Explain each concept separately before explaining
    how they relate to each other.
12. Consider all retrieved contexts.
13. Preserve mathematical formulas and technical details.
14. Verify that every requested component is addressed.
15. If a subquestion lacks evidence, explicitly state that.

Use this output format:

Answer:
<explanation>

Sources:
<relevant lecture filenames>
"""
        },
        {
            "role": "user",
            "content": f"""Context:
{context}

Original Question:
{question}

Answer Outline:
{outline}

Answer every supported component of the outline
and explain how they relate to the original question.
"""
        }
    ]

    answer = generate_answer(messages)

    retrieved_contexts = []

    for i in results:
        retrieved_contexts.append(i["text"])

    return answer, retrieved_contexts


def save_message(session_id, role, content):

    with psycopg.connect(database_url) as conn:

        with conn.cursor() as cur:

            cur.execute("""
                INSERT INTO conversation_history(session_id, role, content)
                VALUES(%s, %s, %s);
            """,(session_id, role, content))

        conn.commit()


def get_history(session_id, limit=6):

    with psycopg.connect(database_url) as conn:

        with conn.cursor() as cur:

            cur.execute("""
                SELECT role, content
                FROM conversation_history
                WHERE session_id = %s
                ORDER BY message_id DESC
                LIMIT %s;
            """, (session_id, limit))

            rows = cur.fetchall()

    return rows[::-1]


def rewrite_question(question, history):

    if not history:
        return question

    conversation = ''

    for i, j in history:
        conversation += f"{i}: {j}\n"

    messages = [
        {'role':'system',
        'content': """You are a contextual query rewriting assistant.

        Follow these rules:
        1. Rewrite follow-up questions into standalone questions
           using the previous conversation history.
        2. Preserve the original meaning and technical terms.
        3. If the question is already standalone, return it unchanged.
        4. Do not introduce information or assumptions.
        5. Return only the rewritten question.
        6. Do not answer the question."""
        },
    {
        'role':'user',
        'content': f"""Conversation History: {conversation}
        Current Question: {question}

        Rewritten Question:"""
    }
]
    rewritten_question = generate_answer(messages)

    return rewritten_question.strip() or question


def conversational_rag(question, session_id):

    # Step 1: Retrieve previous conversation history
    history = get_history(session_id)

    # Step 2: Rewrite the current question
    rewritten_question = rewrite_question(question, history)

    # Step 3: Generate the academic answer
    answer, contexts = rag_answer(
        rewritten_question, method='decomposed'
    )

    # Step 4: Save the original question and answer
    save_message(session_id, 'user', question)

    save_message(session_id, 'assistant', answer)

    return answer


def call_api(question, session_id):

    response = requests.post(
        API_URL,
        json={
            "question": question,
            "session_id": session_id
        },
        timeout=300
    )

    response.raise_for_status()

    return response.json()["answer"]


def create_session():
    return str(uuid.uuid4())


def respond(question, history, session_id):

    if not question.strip():
        return "", history

    try:
        answer = call_api(question, session_id)

    except requests.exceptions.RequestException:
        answer = "Unable to connect to StudyMate AI. Please try again."

    answer = answer.removeprefix("Answer:").strip()

    answer = answer.removeprefix("Answer:").strip()

    answer = answer.removeprefix("Answer:").strip()

    answer = answer.removeprefix("Answer:").strip()

    answer = answer.removeprefix("Answer:").strip()

    history = history + [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer}
    ]

    return "", history


def new_chat():
    return "", [], create_session()


def preprocess(text):

    tokens = re.findall(r'\b\w+\b', text.lower())

    filtered_tokens = []

    for word in tokens:
        if word not in ENGLISH_STOP_WORDS:
            filtered_tokens.append(word)

    return filtered_tokens




def initialize():
    global model, tokenizer, embedding_model
    global index, bm25, chunks, database_url

    database_url = os.environ["DATABASE_URL"].strip()

    artifact_dir = Path(__file__).resolve().parent / "artifacts"

    index, bm25, chunks = load_retrieval_artifacts(artifact_dir)

    model, tokenizer, embedding_model = load_models()

    print("StudyMate AI engine initialized successfully!")
