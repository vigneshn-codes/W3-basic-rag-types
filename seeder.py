import os
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

# 1. Set your API Key
os.environ["OPENAI_API_KEY"] = "your-key-here"

# 2. Sample Data for Research (The "Facts" the AI will find)
data = [
    Document(page_content="LangChain was launched in late 2022 by Harrison Chase. It is a framework for building applications powered by large language models."),
    Document(page_content="Advanced RAG improves retrieval by using query expansion and re-ranking techniques to ensure context relevance."),
    Document(page_content="Corrective RAG (CRAG) is a strategy that uses a retrieval evaluator to trigger a web search if the local knowledge is insufficient."),
    Document(page_content="Self-RAG is a framework where the model self-reflects on its own retrieval and generation using special tokens."),
    Document(page_content="Fusion RAG uses multi-query generation and Reciprocal Rank Fusion (RRF) to combine results from multiple search perspectives.")
]

# 3. Create the Vector Store
print("Initializing ChromaDB and creating embeddings...")
embeddings = OpenAIEmbeddings()
vectorstore = Chroma.from_documents(
    documents=data, 
    embedding=embeddings, 
    persist_directory="./chroma_db"
)

print("✅ Success! Your ChromaDB is now populated in './chroma_db'.")