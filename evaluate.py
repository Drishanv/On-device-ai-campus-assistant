import time
import psutil
import pandas as pd
import os
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate

# Experiment Config (Change K_RETRIEVAL or MODEL_NAME here for Before/After comparison)
CONFIG_NAME = "Experiment (llama3.2:3b, k=2)"
K_RETRIEVAL = 2
MODEL_NAME = "llama3.2:3b"
DB_DIR = "./chroma_db"
EMBED_MODEL = "all-MiniLM-L6-v2"

def run_evaluation():
    df = pd.read_csv("evaluation/test_questions.csv")
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    llm = OllamaLLM(model=MODEL_NAME, temperature=0.1)
    
    prompt = PromptTemplate.from_template("""You are a strict assistant. Answer ONLY from the context below.
If the answer is not in the context, reply: "I cannot find this information in the provided document."

Context:
{context}

Question: {question}
Answer:""")
    chain = prompt | llm

    results = []
    process = psutil.Process(os.getpid())

    print(f"Starting evaluation: {CONFIG_NAME}...")
    for _, row in df.iterrows():
        q = row["question"]
        start_time = time.time()
        docs = db.similarity_search(q, k=K_RETRIEVAL)
        context = "\n\n".join([f"[Page {d.metadata.get('page', 0)+1}]: {d.page_content}" for d in docs])
        ans = chain.invoke({"context": context, "question": q})
        elapsed = round(time.time() - start_time, 2)
        mem_mb = round(process.memory_info().rss / (1024 * 1024), 2)
        pages = [d.metadata.get("page", 0) + 1 for d in docs]

        print(f"[Q{row['id']}] {elapsed}s | RAM: {mem_mb} MB | Pages: {pages}")
        results.append({
            "id": row["id"],
            "difficulty": row["difficulty"],
            "question": q,
            "model_answer": ans.strip(),
            "source_pages": str(pages),
            "response_time_sec": elapsed,
            "memory_mb": mem_mb,
            "manual_score_0_or_1": "",
            "hallucinated_yes_no": ""
        })

    out_df = pd.DataFrame(results)
    out_path = "evaluation/eval_results.csv"
    out_df.to_csv(out_path, index=False)
    print(f"\nDone! Results saved to {out_path}")
    print(f"Avg Response Time: {out_df['response_time_sec'].mean():.2f} sec")
    print(f"Peak RAM (Script): {out_df['memory_mb'].max():.2f} MB")

if __name__ == "__main__":
    run_evaluation()