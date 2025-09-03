import json
from langchain.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import FAISS

# Load embedding model
embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

# Load FAISS index
vectorstore = FAISS.load_local(
    "cricketers_data/faiss_index",
    embeddings=embeddings,
    allow_dangerous_deserialization=True
)

# Load original cricketer data
with open("cricketers.json") as f:
    cricketers = json.load(f)

# Function to get full details by name
def answer_query(name: str) -> dict:
    docs = vectorstore.similarity_search(name, k=1)
    if not docs:
        return {
            "description": "Description not found.",
            "stats": "",
            "greatest_match": "",
            "achievements": ""
        }

    matched_name = docs[0].metadata.get("name")

    # Look up full details in JSON
    for player in cricketers:
        if player["name"].lower() == matched_name.lower():
            return player

    # If not found
    return {
        "description": docs[0].page_content,
        "stats": "",
        "greatest_match": "",
        "achievements": ""
    }
