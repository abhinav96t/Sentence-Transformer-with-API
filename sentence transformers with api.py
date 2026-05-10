from sentence_transformers import SentenceTransformer
import chromadb
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

model = SentenceTransformer('all-MiniLM-L6-v2')
client = chromadb.Client()
collection = client.create_collection("leads")

app = FastAPI()

class StoreInput(BaseModel):
    id: str
    text: str

class QueryInput(BaseModel):
    text: str
    n_results: int = 3

@app.post("/store")
def store(input: StoreInput):
    try:
        embedding = model.encode(input.text).tolist()
        collection.add(
            embeddings=[embedding],
            documents=[input.text],
            ids=[input.id]
        )
        return {"status": "stored", "id": input.id}
    except Exception as e:
        return {"error": str(e)}

@app.post("/retrieve")
def retrieve(input: QueryInput):
    try:
        if not input.text.strip():
            return {"error": "Empty input received"}
        embedding = model.encode(input.text).tolist()
        results = collection.query(
            query_embeddings=[embedding],
            n_results=input.n_results
        )
        return {"results": results['documents']}
    except Exception as e:
        return {"error": str(e)}
print("API running — open http://localhost:420/docs to test")
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=420)