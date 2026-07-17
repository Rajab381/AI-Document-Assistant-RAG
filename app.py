import ollama
from pathlib import Path
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sentence_transformers import SentenceTransformer, util

print("=" * 60)
print("        AI Bootcamp - RAG Module")
print("=" * 60)

pdf_path = Path("documents") / "sample.pdf"

reader = PdfReader(pdf_path)

text = ""

for page in reader.pages:
    extracted = page.extract_text()

    if extracted:
        text += extracted + "\n"

print(f"\nTotal Characters : {len(text)}")

# -------------------------------
# Chunking
# -------------------------------

chunk_size = 500
overlap = 100

chunks = []

start = 0

while start < len(text):

    end = start + chunk_size

    chunk = text[start:end]

    chunks.append(chunk)

    start += chunk_size - overlap

for i in range(0, len(text), chunk_size):
    chunk = text[i:i + chunk_size]
    chunks.append(chunk)

print(f"\nTotal Chunks : {len(chunks)}")

print("\n========== FIRST CHUNK ==========\n")

print(chunks[0])

print("\n================================")

for i, chunk in enumerate(chunks[:3]):
    print(f"\n--- Chunk {i+1} ---")
    print(chunk[:200])

print("\nLoading Embedding Model...")

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

print("✅ Embedding Model Loaded")

print("\nGenerating Embeddings...")

embeddings = embedding_model.encode(chunks)

print("✅ Embeddings Generated")

print("\nEmbedding Information")
print("--------------------------")

print(f"Total Embeddings : {len(embeddings)}")
print(f"Embedding Dimension : {len(embeddings[0])}")

query = input("\nAsk a question about the PDF:\n> ")
query_embedding = embedding_model.encode(query)
scores = util.cos_sim(query_embedding, embeddings)[0]

best_index = scores.argmax().item()

print("\nBest Matching Chunk")
print("-" * 40)

context = chunks[best_index]

prompt = f"""
You are an AI assistant.

Answer ONLY using the information provided below.

If the answer is not present, simply say:
'I could not find that information in the document.'

Document:

{context}

Question:

{query}

Answer:
"""
response = ollama.chat(

    model="llama3.2:3b",

    messages=[

        {
            "role": "user",
            "content": prompt
        }

    ]

)

print("\n" + "="*60)
print("AI Answer")
print("="*60)

print(response["message"]["content"])