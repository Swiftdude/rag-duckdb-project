import duckdb
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer

DB_PATH = "rag.duckdb"
DATA_FILE = "data/notes.txt"

model = SentenceTransformer("all-MiniLM-L6-v2")


def chunk_text(text, chunk_size=500):
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i + chunk_size])
    return chunks


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def build_database():
    con = duckdb.connect(DB_PATH)

    con.execute("""
        CREATE OR REPLACE TABLE chunks (
            id INTEGER,
            text VARCHAR,
            embedding FLOAT[]
        )
    """)

    with open(DATA_FILE, "r", encoding="utf-8") as file:
        text = file.read()

    chunks = chunk_text(text)

    for i, chunk in enumerate(chunks):
        embedding = model.encode(chunk).tolist()

        con.execute(
            "INSERT INTO chunks VALUES (?, ?, ?)",
            [i, chunk, embedding]
        )

    con.close()


def search(question, top_k=3):
    con = duckdb.connect(DB_PATH)

    question_embedding = model.encode(question)

    rows = con.execute("SELECT id, text, embedding FROM chunks").fetchall()

    scored_chunks = []

    for chunk_id, text, embedding in rows:
        score = cosine_similarity(question_embedding, np.array(embedding))
        scored_chunks.append((text, score))

    scored_chunks.sort(key=lambda x: x[1], reverse=True)

    con.close()

    return scored_chunks[:top_k]


def answer_question(question):
    results = search(question)

    context = "\n\n".join([text for text, score in results])

    print("\nRetrieved context:")
    print(context)

    print("\nFake LLM answer:")
    print("Based on the retrieved context, your answer should be written here.")


build_database()

question = input("Ask a question: ")
answer_question(question)