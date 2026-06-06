from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any
from ollama import Client
import numpy as np

app = FastAPI(title="Visual LangChain Execution Engine Backend")

# ◄ ADD THIS CORS BLOCK RIGHT HERE ►
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows your browser to fetch securely
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- DATA SCHEMAS FOR THE GRAPH CANVAS ---
class CanvasNode(BaseModel):
    id: str
    type: str  # text_input, retriever, llm_engine, rag_agent
    properties: Dict[str, Any]

class CanvasEdge(BaseModel):
    source: str
    target: str

class WorkflowGraph(BaseModel):
    nodes: List[CanvasNode]
    edges: List[CanvasEdge]
    user_query: str

# Mock Internal Vector Database State for Canvas RAG Node Demonstration
MOCK_VECTOR_STORE = [
    {"text": "Standard Protocol 101: Remote connection parameters must target port 11434.", "embedding": None},
    {"text": "Security Update: External GPU routing needs an explicit OLLAMA_HOST environment variable set to 0.0.0.0.", "embedding": None}
]

# --- BACKEND RESOLVER ENGINE ---
def execute_graph_runtime(graph: WorkflowGraph) -> str:
    # 1. Map nodes by their IDs for fast lookups
    node_map = {node.id: node for node in graph.nodes}
    
    # 2. Build adjacency references from graphical edges
    connections = {}
    for edge in graph.edges:
        if edge.target not in connections:
            connections[edge.target] = []
        connections[edge.target].append(edge.source)

    # Find specific functional blocks inside the user's layout topology
    llm_node = next((n for n in graph.nodes if n.type == "llm_engine"), None)
    rag_node = next((n for n in graph.nodes if n.type == "rag_agent"), None)
    
    if not llm_node:
        raise HTTPException(status_code=400, detail="Pipeline Assembly Broken: Missing an LLM Engine Node.")

    # Target configuration endpoint for external GPU
    target_host = llm_node.properties.get("ollama_host", "http://10.22.45.12:11434")
    target_model = llm_node.properties.get("model_name", "mistral:latest")
    ollama_client = Client(host=target_host)

    # Scenario A: User built a standard isolated LLM Chain on the canvas
    if not rag_node:
        prompt = f"Respond to the following prompt directly:\n{graph.user_query}"
        response = ollama_client.generate(model=target_model, prompt=prompt)
        return response["response"]

    # Scenario B: User wired up an advanced vector-store retrieval RAG node block
    else:
        try:
            # Generate vector embedding for user query
            embed_model = rag_node.properties.get("embedding_model", "nomic-embed-text")
            q_emb = ollama_client.embeddings(model=embed_model, prompt=graph.user_query)["embedding"]
            
            best_chunk = ""
            best_score = -1
            
            # Simple vector mapping phase mimicking a native LangChain database node
            for chunk in MOCK_VECTOR_STORE:
                if chunk["embedding"] is None:
                    chunk["embedding"] = ollama_client.embeddings(model=embed_model, prompt=chunk["text"])["embedding"]
                
                # Compute similarity metrics
                score = np.dot(q_emb, chunk["embedding"]) / (np.linalg.norm(q_emb) * np.linalg.norm(chunk["embedding"]))
                if score > best_score:
                    best_score = score
                    best_chunk = chunk["text"]
            
            # Augment generation prompt
            augmented_prompt = (
                f"Using the context segment dragged into the graph layout, answer the user query completely.\n"
                f"CONTEXT SOURCE:\n{best_chunk}\n\n"
                f"USER QUERY: {graph.user_query}"
            )
            
            response = ollama_client.generate(model=target_model, prompt=augmented_prompt)
            return f" [Retrieved Node Layer Content: '{best_chunk}']\n\n{response['response']}"
            
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Visual matrix calculation broke: {str(e)}")

@app.post("/workflow/run")
async def compile_and_run_workflow(graph: WorkflowGraph):
    output_response = execute_graph_runtime(graph)
    return {
        "status": "executed",
        "output": output_response
    }