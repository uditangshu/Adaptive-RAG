"""
LangGraph Pipeline Builder - Creates stateful RAG workflow graph.
"""
from typing import Dict, Any, Literal
from langgraph.graph import StateGraph, END
from .state_models import RAGState
from .query_reformulator import QueryReformulator
from .query_classifier import QueryClassifier
from .document_retriever import DocumentRetriever
from .document_reranker import DocumentReranker
from .answer_generator import AnswerGenerator


class LangGraphRAG:
    """LangGraph-based RAG pipeline with conditional routing."""
    
    def __init__(self):
        """Initialize graph components."""
        self.reformulator = None
        self.classifier = None
        self.retriever = None
        self.reranker = None
        self.generator = None
        self.graph = None
    
    def setup(self, llm=None, reformulation_llm=None, ensemble_retriever=None, reranker_model=None):
        """Setup agents and build graph.
        
        Args:
            llm: Language model for answer generation (Gemini)
            reformulation_llm: Language model for query reformulation (Groq)
            ensemble_retriever: Hybrid retriever (BM25 + vector)
            reranker_model: Cross-encoder for reranking
        """
        # Initialize agents with separate LLMs
        self.reformulator = QueryReformulator(llm=reformulation_llm or llm)
        self.classifier = QueryClassifier()
        self.retriever = DocumentRetriever(ensemble_retriever=ensemble_retriever)
        self.reranker = DocumentReranker(reranker_model=reranker_model)
        self.generator = AnswerGenerator(llm=llm)
        
        # Build graph
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build LangGraph workflow."""
        # Create graph
        workflow = StateGraph(RAGState)
        
        # Add nodes (agents)
        workflow.add_node("reformulate", self._reformulate_node)
        workflow.add_node("classify", self._classify_node)
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("filter", self._filter_node)
        workflow.add_node("rerank", self._rerank_node)
        workflow.add_node("generate", self._generate_node)
        
        # Define edges
        workflow.add_edge("reformulate", "classify")
        workflow.add_edge("classify", "retrieve")
        
        # Conditional: filter only if filters detected
        workflow.add_conditional_edges(
            "retrieve",
            self._should_filter,
            {
                "filter": "filter",
                "rerank": "rerank"
            }
        )
        
        workflow.add_edge("filter", "rerank")
        workflow.add_edge("rerank", "generate")
        workflow.add_edge("generate", END)
        
        # Set entry point
        workflow.set_entry_point("reformulate")
        
        return workflow.compile()
    
    # Node implementations
    def _reformulate_node(self, state: RAGState) -> Dict[str, Any]:
        """Node: Query reformulation."""
        print("\n[1/6] [LLM] Query Reformulation...")
        reformulated = self.reformulator.reformulate(state["question"])
        return {"reformulated_query": reformulated, "pipeline_stage": "reformulation"}
    
    def _classify_node(self, state: RAGState) -> Dict[str, Any]:
        """Node: Query classification."""
        print("\n[2/6] [CLASSIFY] Query Classification...")
        query_info = self.classifier.classify(state["question"])
        print(f"Type: {query_info['type']}, Filters: {query_info['filters']}")
        return {
            "query_type": query_info['type'],
            "filters": query_info['filters'],
            "recommended_k": query_info['recommended_k'],
            "pipeline_stage": "classification"
        }
    
    def _retrieve_node(self, state: RAGState) -> Dict[str, Any]:
        """Node: Document retrieval."""
        print("\n[3/6] [STATS] Document Retrieval...")
        docs = self.retriever.retrieve(state["reformulated_query"], top_k=200)
        return {"retrieved_docs": docs, "pipeline_stage": "retrieval"}
    
    def _filter_node(self, state: RAGState) -> Dict[str, Any]:
        """Node: Metadata filtering."""
        print("\n[4/6] [SEARCH] Metadata Filtering...")
        filtered = self.retriever.filter_by_metadata(
            state["retrieved_docs"],
            state["filters"]
        )
        return {"filtered_docs": filtered, "pipeline_stage": "filtering"}
    
    def _rerank_node(self, state: RAGState) -> Dict[str, Any]:
        """Node: Document reranking."""
        print("\n[5/6] [FAST] Document Reranking...")
        
        # Use filtered docs if available, otherwise retrieved
        docs_to_rerank = state.get("filtered_docs", state["retrieved_docs"])
        
        # Determine top_k
        top_k = state.get("override_k") or state["recommended_k"]
        
        reranked = self.reranker.rerank(
            state["reformulated_query"],
            docs_to_rerank,
            top_k=top_k,
            query_type=state["query_type"]
        )
        return {"reranked_docs": reranked, "pipeline_stage": "reranking"}
    
    def _generate_node(self, state: RAGState) -> Dict[str, Any]:
        """Node: Answer generation."""
        print("\n[6/6] [GENERATE] Answer Generation...")
        result = self.generator.generate(
            state["question"],
            state["reranked_docs"],
            query_type=state["query_type"]
        )
        
        # Handle error case
        if "error" in result:
            return {
                "answer": "",
                "error": result["error"],
                "pipeline_stage": "generation"
            }
        
        return {
            "answer": result.get("answer", ""),
            "pipeline_stage": "generation"
        }
    
    # Conditional edge logic
    def _should_filter(self, state: RAGState) -> Literal["filter", "rerank"]:
        """Decide whether to filter by metadata."""
        if state["filters"]:
            return "filter"
        return "rerank"
    
    def process_query(self, question: str, override_k: int = None) -> Dict[str, Any]:
        """Process query through LangGraph pipeline.
        
        Args:
            question: User question
            override_k: Optional override for top_k
            
        Returns:
            Dictionary with answer and metadata
        """
        print("\n" + "="*60)
        print("[START] LANGGRAPH RAG PIPELINE")
        print("="*60)
        
        # Initial state
        initial_state: RAGState = {
            "question": question,
            "override_k": override_k,
            "reformulated_query": "",
            "query_type": "",
            "filters": {},
            "recommended_k": 10,
            "retrieved_docs": [],
            "filtered_docs": [],
            "reranked_docs": [],
            "answer": "",
            "error": None,
            "pipeline_stage": "init"
        }
        
        try:
            # Run graph
            final_state = self.graph.invoke(initial_state)
            
            # Build response
            result = {
                "answer": final_state["answer"],
                "source_documents": final_state["reranked_docs"],
                "num_sources": len(final_state["reranked_docs"]),
                "query_type": final_state["query_type"],
                "filters_applied": final_state["filters"],
                "reformulated_query": final_state["reformulated_query"],
                "pipeline": "langgraph"
            }
            
            print("\n" + "="*60)
            print(f"[OK] Pipeline complete! {result['num_sources']} sources")
            print("="*60 + "\n")
            
            return result
            
        except Exception as e:
            print(f"\n[ERROR] Pipeline error: {str(e)}\n")
            return {"error": f"LangGraph pipeline error: {str(e)}"}
