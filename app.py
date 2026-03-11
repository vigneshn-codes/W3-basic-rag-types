import os
from flask import Flask, request, jsonify
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

app = Flask(__name__)
os.environ["OPENAI_API_KEY"] = "your-key-here"

# --- SHARED COMPONENTS ---
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
embeddings = OpenAIEmbeddings()
# Initialize Chroma (Assumes you have a collection named 'research')
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
retriever = vectorstore.as_retriever()

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# --- RAG STRATEGY 1: ADVANCED RAG (Query Expansion) ---
def advanced_rag(query):
    # Logic: Rewrite the user query to be more 'search-friendly'
    rewrite_prompt = ChatPromptTemplate.from_template("Rewrite this query for a vector search: {query}")
    rewriter = rewrite_prompt | llm | StrOutputParser()
    better_query = rewriter.invoke({"query": query})
    
    docs = retriever.invoke(better_query)
    context = "\n".join([d.page_content for d in docs])
    return f"Retrieved via Query Rewriting: {context[:200]}..."

# --- RAG STRATEGY 2: FUSION RAG (Multi-Query) ---
def fusion_rag(query):
    # Logic: Generate 3 versions of the question to catch more context
    fusion_prompt = ChatPromptTemplate.from_template("Generate 3 different versions of this question: {query}")
    versions = (fusion_prompt | llm | StrOutputParser()).invoke({"query": query}).split("\n")
    
    all_docs = []
    for q in versions:
        all_docs.extend(retriever.invoke(q))
    # In a real app, you'd use Reciprocal Rank Fusion (RRF) here
    return f"Retrieved {len(all_docs)} documents using 3 query variations."

# --- RAG STRATEGY 3: CORRECTIVE RAG (CRAG) ---
def corrective_rag(query):
    # Logic: Grade the documents. If irrelevant, simulate a 'Web Search'
    docs = retriever.invoke(query)
    # Simple 'Grader' logic: If query words aren't in docs, it's 'Poor'
    if not any(word in docs[0].page_content.lower() for word in query.lower().split()):
        return "CRAG Logic: Low relevance detected. Falling back to Simulated Web Search..."
    return "CRAG Logic: High relevance. Using Vector Store context."

# --- RAG STRATEGY 4: SELF-RAG (Self-Correction) ---
def self_rag(query):
    # 1. Define a specific prompt for the RAG step
    rag_prompt = ChatPromptTemplate.from_template("""
    Answer the question based only on the following context:
    {context}
    
    Question: {question}
    """)

    # 2. Build the chain correctly: 
    # Input -> Dict -> Prompt -> LLM -> String
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()} 
        | rag_prompt 
        | llm
    )
    
    # 3. Invoke and get the content
    initial_answer = rag_chain.invoke(query).content
    
    # The rest of your checking logic
    check_prompt = f"Does this answer the question '{query}'? Answer YES or NO: {initial_answer}"
    score = llm.invoke(check_prompt).content
    
    if "NO" in score:
        return f"Self-RAG Critique: The initial answer was deemed insufficient. \nInitial: {initial_answer}"
    return initial_answer

# --- RAG STRATEGY 5: SPECULATIVE RAG (Draft & Verify) ---
def speculative_rag(query):
    # Logic: Use a 'fast' model for a draft and a 'smart' model to finalize
    # Here we simulate the fast model by using a lower temperature
    fast_llm = ChatOpenAI(model="gpt-4o-mini", temperature=1) 
    draft = fast_llm.invoke(f"Draft a quick answer for: {query}").content
    final = llm.invoke(f"Refine this draft into a professional script: {draft}").content
    return f"Speculative Result: {final}"

@app.route('/process', methods=['POST'])
def process():
    data = request.json
    mode = data['mode']
    query = data['query']
    
    if mode == "Advanced": res = advanced_rag(query)
    elif mode == "Fusion": res = fusion_rag(query)
    elif mode == "Corrective": res = corrective_rag(query)
    elif mode == "Self-RAG": res = self_rag(query)
    elif mode == "Speculative": res = speculative_rag(query)
    
    return jsonify({"output": res})

if __name__ == "__main__":
    app.run(port=5000)