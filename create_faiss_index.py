import json
import os
from sentence_transformers import SentenceTransformer
from langchain_community.vectorstores import FAISS
from langchain.schema import Document

# 1. Load cricketer data
with open("cricketers.json") as f:
    cricketers = json.load(f)

# 2. Convert each description into a Document
docs = [Document(page_content=c["description"], metadata={"name": c["name"]}) for c in cricketers]

# 3. Load embedding model
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# 4. Wrapper for LangChain FAISS
class SentenceTransformerEmbeddings:
    def __init__(self, model):
        self.model = model

    def embed_documents(self, texts):
        return self.model.encode(texts, show_progress_bar=True).tolist()

    def embed_query(self, text):
        return self.model.encode([text])[0].tolist()

embeddings = SentenceTransformerEmbeddings(embedding_model)

# 5. Create FAISS vectorstore
vectorstore = FAISS.from_texts(
    texts=[doc.page_content for doc in docs],
    embedding=embeddings,
    metadatas=[doc.metadata for doc in docs]
)

# 6. Save FAISS vectorstore locally
os.makedirs("cricketers_data", exist_ok=True)
vectorstore.save_local("cricketers_data/faiss_index")

print("✅ FAISS index created successfully!")
