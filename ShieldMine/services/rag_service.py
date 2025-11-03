"""
RAG service - Handles RAG system building and querying.
"""
from typing import Dict, Any
from fastapi import HTTPException
from schemas import RAGBuildRequest, AskRequest
from services.state import app_state


class RAGService:
    """Service for RAG operations."""
    
    @staticmethod
    def build_rag(req: RAGBuildRequest) -> Dict[str, Any]:
        """Build RAG system with specified configuration.
        
        Args:
            req: RAG build configuration
            
        Returns:
            Build status and configuration details
        """
        if app_state.df is None:
            raise HTTPException(
                status_code=400, 
                detail="No dataset uploaded. Use /upload or /load-local first."
            )
        
        # Hardcoded API keys
        groq_api_key = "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"
        gemini_api_key = "AIzaSyB23XuL72MySFmwKNEMbea5qL-RvGVa6Ic"
        
        # Load models
        ok = app_state.rag.load_models(
            req.embedding_model, 
            req.reranker_model, 
            gemini_api_key if req.use_gemini else None, 
            req.use_gemini
        )
        if not ok:
            raise HTTPException(status_code=500, detail="Failed to load models")
        
        # Create documents
        documents = app_state.doc_processor.create_documents_from_csv(app_state.df)
        if not documents:
            raise HTTPException(status_code=500, detail="Failed to create documents")
        
        # Build retrievers
        ok = app_state.rag.build_retrievers(
            documents, 
            bm25_k=req.bm25_k,
            vector_k=req.vector_k,
            bm25_weight=req.bm25_weight, 
            df=app_state.df
        )
        if not ok:
            raise HTTPException(status_code=500, detail="Failed to build retrievers")
        
        # Setup Gemini LLM for answer generation
        ok = app_state.rag.setup_llm(gemini_api_key, "gemini-2.0-flash-exp", use_gemini=True)
        if not ok:
            raise HTTPException(status_code=500, detail="Failed to setup LLM")
        
        # Setup Groq LLM for query reformulation
        from langchain_groq import ChatGroq
        groq_llm = ChatGroq(
            groq_api_key=groq_api_key,
            model_name="llama-3.3-70b-versatile",
            temperature=0.1
        )
        
        # Store rerank_top_k
        app_state.rag.rerank_top_k = req.rerank_top_k
        
        # Setup LangGraph RAG system with separate LLMs
        app_state.langgraph_rag.setup(
            llm=app_state.rag.llm,  # Gemini for generation
            reformulation_llm=groq_llm,  # Groq for reformulation
            ensemble_retriever=app_state.rag.ensemble_retriever,
            reranker_model=app_state.rag.reranker
        )
        
        return {
            "documents": len(documents), 
            "reranker_available": app_state.rag.reranker is not None,
            "cache_enabled": True,
            "embedding_model": "Google Gemini (768-dim)" if req.use_gemini else req.embedding_model,
            "reranker_model": req.reranker_model,
            "llm_model": {
                "reformulation": "Groq Llama 3.3 70B (fast, efficient)",
                "generation": "Gemini 2.0 Flash Exp (1M token context, 8K output)"
            },
            "architecture": "langgraph",
            "retrieval_config": {
                "bm25_weight": req.bm25_weight,
                "bm25_k": req.bm25_k,
                "vector_k": req.vector_k,
                "rerank_top_k": req.rerank_top_k
            },
            "adaptive_strategy": {
                "enabled": True,
                "aggregation_limit": 100,
                "analytical_limit": 40,
                "specific_limit": 10,
                "supports_prefiltering": True,
                "auto_filter_detection": ["year", "state"]
            },
            "quality": "High (Gemini)" if req.use_gemini else f"High (BGE, {req.embedding_model.split('/')[-1]})"
        }
    
    @staticmethod
    def ask_question(req: AskRequest) -> Dict[str, Any]:
        """Ask a question using LangGraph RAG.
        
        Args:
            req: Question request
            
        Returns:
            Answer with metadata
        """
        if (app_state.df is None or 
            app_state.rag.ensemble_retriever is None or 
            app_state.rag.llm is None):
            raise HTTPException(status_code=400, detail="RAG is not initialized")
        
        # Use LangGraph architecture
        return app_state.langgraph_rag.process_query(req.question, req.top_k)
    
    @staticmethod
    def get_cache_info() -> Dict[str, Any]:
        """Get embeddings cache information."""
        return app_state.rag.cache.get_cache_info()
    
    @staticmethod
    def clear_cache() -> Dict[str, str]:
        """Clear embeddings cache."""
        app_state.rag.cache.clear_cache()
        return {"status": "cache cleared"}
