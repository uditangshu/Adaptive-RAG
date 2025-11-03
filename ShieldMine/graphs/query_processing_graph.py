"""
Query Processing Graph - Real-time pipeline for answering student queries.

Architecture:
    QueryUnderstanding → IndexSelection → Retrieval → Reranking → AnswerGeneration → CitationFormatting

Loads pre-built indices from Data Processing Graph output.
"""
from typing import TypedDict, List, Dict, Any, Optional, Annotated
from langgraph.graph import StateGraph, END
from langchain_core.documents import Document
import operator


class QueryState(TypedDict):
    """State schema for query processing pipeline."""
    # Input
    student_id: str
    raw_query: str
    collection_name: str
    
    # Processing stages
    reformulated_query: str
    detected_intent: str  # factual, conceptual, procedural, analytical, comparison
    detected_filters: Dict[str, Any]  # dynamic filters based on schema
    selected_index_type: str  # dense, sparse, hybrid, table
    
    retrieved_docs: List[Document]
    reranked_docs: List[Document]
    
    # Output
    answer: str
    citations: List[Dict[str, Any]]
    confidence_score: float
    
    # Error tracking
    errors: Annotated[List[str], operator.add]
    current_stage: str


class QueryProcessingGraph:
    """LangGraph-based query processing pipeline."""
    
    def __init__(self):
        """Initialize query processing graph."""
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Construct the query processing graph with nodes and edges."""
        workflow = StateGraph(QueryState)
        
        # Add nodes
        workflow.add_node("query_understanding", self.query_understanding_node)
        workflow.add_node("index_selection", self.index_selection_node)
        workflow.add_node("retrieval", self.retrieval_node)
        workflow.add_node("reranking", self.reranking_node)
        workflow.add_node("answer_generation", self.answer_generation_node)
        workflow.add_node("citation_formatting", self.citation_formatting_node)
        
        # Define edges
        workflow.set_entry_point("query_understanding")
        workflow.add_edge("query_understanding", "index_selection")
        workflow.add_edge("index_selection", "retrieval")
        workflow.add_edge("retrieval", "reranking")
        workflow.add_edge("reranking", "answer_generation")
        workflow.add_edge("answer_generation", "citation_formatting")
        workflow.add_edge("citation_formatting", END)
        
        return workflow.compile()
    
    # ==================== NODE IMPLEMENTATIONS ====================
    
    def query_understanding_node(self, state: QueryState) -> QueryState:
        """Understand query intent and extract dynamic filters."""
        print(f"[QUERY UNDERSTANDING] Analyzing: '{state['raw_query']}'")
        
        try:
            from agents.adaptive_query_agent import AdaptiveQueryAgent
            from state.shared_state import ProcessedDataRegistry
            
            agent = AdaptiveQueryAgent()
            
            # Get student's schema for context
            registry = ProcessedDataRegistry()
            collections = registry.get_active_collections(state['student_id'])
            student_schema = None
            for coll_meta in collections.values():
                if coll_meta.get('collection_name') == state['collection_name']:
                    student_schema = coll_meta.get('schema')
                    break
            
            analysis = agent.analyze_query(
                raw_query=state['raw_query'],
                student_schema=student_schema,
                student_id=state['student_id']
            )
            
            state['reformulated_query'] = analysis['reformulated_query']
            state['detected_intent'] = analysis['detected_intent']
            state['detected_filters'] = analysis['detected_filters']
            state['current_stage'] = 'query_understanding'
            
            print(f"[OK] Intent: {analysis['detected_intent']}, Filters: {analysis['detected_filters']}")
            return state
            
        except Exception as e:
            state['errors'] = [f"Query understanding error: {str(e)}"]
            state['current_stage'] = 'error'
            return state
    
    def index_selection_node(self, state: QueryState) -> QueryState:
        """Select optimal index type based on query intent."""
        print(f"[FILTER] [INDEX SELECTION] Selecting retrieval strategy...")
        
        try:
            intent = state['detected_intent']
            
            # Route based on intent
            if intent in ['factual', 'conceptual']:
                index_type = 'dense'  # Semantic search for concepts
            elif intent == 'procedural':
                index_type = 'sparse'  # Keyword search for steps/instructions
            elif intent in ['analytical', 'comparison']:
                index_type = 'hybrid'  # Both semantic and keyword
            else:
                index_type = 'hybrid'  # Default to hybrid
            
            state['selected_index_type'] = index_type
            state['current_stage'] = 'index_selection'
            
            print(f"[OK] Selected: {index_type} retrieval")
            return state
            
        except Exception as e:
            state['errors'] = state.get('errors', []) + [f"Index selection error: {str(e)}"]
            state['current_stage'] = 'error'
            return state
    
    def retrieval_node(self, state: QueryState) -> QueryState:
        """Retrieve relevant documents from Qdrant."""
        print(f"[SEARCH] [RETRIEVAL] Searching collection '{state['collection_name']}'...")
        
        try:
            from storage.vector_db import QdrantManager
            from langchain_huggingface import HuggingFaceEmbeddings
            from langchain_core.documents import Document
            
            vector_db = QdrantManager(use_local=True)
            embeddings_model = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={"device": "cpu"}
            )
            
            # Generate query embedding
            query_embedding = embeddings_model.embed_query(state['reformulated_query'])
            
            # Search Qdrant
            results = vector_db.search(
                collection_name=state['collection_name'],
                query_embedding=query_embedding,
                top_k=30,
                filters=state['detected_filters'] if state['detected_filters'] else None
            )
            
            # Convert to LangChain Documents
            docs = [
                Document(
                    page_content=r['content'],
                    metadata=r['metadata']
                )
                for r in results
            ]
            
            state['retrieved_docs'] = docs
            state['current_stage'] = 'retrieval'
            
            print(f"[OK] Retrieved {len(docs)} documents")
            return state
            
        except Exception as e:
            state['errors'] = state.get('errors', []) + [f"Retrieval error: {str(e)}"]
            state['retrieved_docs'] = []
            state['current_stage'] = 'error'
            return state
    
    def reranking_node(self, state: QueryState) -> QueryState:
        """Rerank documents using cross-encoder."""
        print(f"[STATS] [RERANKING] Reranking top documents...")
        
        try:
            from sentence_transformers import CrossEncoder
            
            # Load reranker
            reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
            
            # Rerank documents
            query = state['raw_query']
            docs = state['retrieved_docs']
            
            if not docs:
                state['reranked_docs'] = []
                return state
            
            pairs = [(query, doc.page_content) for doc in docs]
            scores = reranker.predict(pairs)
            
            # Sort by score
            doc_score_pairs = list(zip(docs, scores))
            doc_score_pairs.sort(key=lambda x: x[1], reverse=True)
            
            # Adaptive top_k based on intent
            if state['detected_intent'] in ['analytical', 'comparison']:
                top_k = 20  # More documents for analysis
            else:
                top_k = 10
            
            reranked = [doc for doc, score in doc_score_pairs[:top_k]]
            
            state['reranked_docs'] = reranked
            state['current_stage'] = 'reranking'
            
            print(f"[OK] Reranked to top {len(reranked)} documents")
            return state
            
        except Exception as e:
            # Fallback to original order if reranking fails
            state['reranked_docs'] = state['retrieved_docs'][:10]
            state['errors'] = state.get('errors', []) + [f"Reranking warning: {str(e)}"]
            state['current_stage'] = 'reranking'
            return state
    
    def answer_generation_node(self, state: QueryState) -> QueryState:
        """Generate answer using LLM."""
        print(f"[INFO] [ANSWER GENERATION] Generating answer...")
        
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            from langchain_core.prompts import ChatPromptTemplate
            import os
            
            # Initialize LLM with load balancing
            import random
            llm = None
            providers = []
            
            # Add available providers
            try:
                from langchain_groq import ChatGroq
                providers.append(('groq', lambda: ChatGroq(
                    model="llama-3.3-70b-versatile",
                    temperature=0.1,
                    groq_api_key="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"
                )))
            except:
                pass
            
            providers.append(('gemini', lambda: ChatGoogleGenerativeAI(
                model="gemini-2.0-flash-exp",
                google_api_key="AIzaSyB23XuL72MySFmwKNEMbea5qL-RvGVa6Ic",
                temperature=0.1,
                max_output_tokens=4096
            )))
            
            # Randomly select provider to distribute load
            name, provider_fn = random.choice(providers)
            llm = provider_fn()
            print(f"[OK] Using {name} for answer generation")
            
            # Build context
            context_parts = []
            for i, doc in enumerate(state['reranked_docs']):
                metadata_info = []
                if hasattr(doc, 'metadata') and doc.metadata:
                    for key, value in doc.metadata.items():
                        if key not in ['embedding', 'vector']:
                            metadata_info.append(f"{key}: {value}")
                
                doc_header = f"Document {i+1}"
                if metadata_info:
                    doc_header += f" ({', '.join(metadata_info)})"
                
                context_parts.append(f"{doc_header}:\n{doc.page_content}")
            
            context = "\n\n".join(context_parts)
            
            # Adaptive prompt based on intent
            if state['detected_intent'] == 'analytical':
                instruction = "Analyze the provided documents and identify patterns, trends, and insights."
            elif state['detected_intent'] == 'comparison':
                instruction = "Compare and contrast the information across the provided documents."
            elif state['detected_intent'] == 'procedural':
                instruction = "Provide step-by-step instructions based on the documents."
            else:
                instruction = "Provide a comprehensive answer based on the documents."
            
            prompt_template = f"""You are an intelligent study assistant helping a student understand their uploaded materials.

{instruction}

Context from student's documents ({len(state['reranked_docs'])} documents):
{context}

Student's question: {state['raw_query']}

Instructions:
1. Answer based ONLY on the provided context
2. Be clear, accurate, and educational
3. Cite document numbers when referencing specific information
4. If the context doesn't contain enough information, acknowledge it
5. Structure your answer clearly with headings if appropriate

Answer:"""
            
            print(f"   Generating answer with {name}...")
            print(f"   Context length: {len(context)} chars, {len(state['reranked_docs'])} docs")
            
            try:
                response = llm.invoke(prompt_template)
                state['answer'] = response.content
                print(f"[OK] Answer generated ({len(response.content)} chars)")
            except Exception as llm_error:
                print(f"[ERROR] {name} failed to generate answer: {llm_error}")
                # Try fallback provider
                if len(providers) > 1:
                    other_providers = [p for p in providers if p[0] != name]
                    if other_providers:
                        fallback_name, fallback_fn = other_providers[0]
                        try:
                            print(f"   Trying fallback: {fallback_name}")
                            fallback_llm = fallback_fn()
                            response = fallback_llm.invoke(prompt_template)
                            state['answer'] = response.content
                            print(f"[OK] Fallback {fallback_name} succeeded ({len(response.content)} chars)")
                        except Exception as fallback_error:
                            print(f"[ERROR] Fallback also failed: {fallback_error}")
                            state['answer'] = "I encountered an error generating the answer. Please try rephrasing your question."
                else:
                    state['answer'] = "I encountered an error generating the answer. Please try rephrasing your question."
            
            state['current_stage'] = 'answer_generation'
            
            print(f"[OK] Answer generated ({len(response.content)} characters)")
            return state
            
        except Exception as e:
            state['errors'] = state.get('errors', []) + [f"Answer generation error: {str(e)}"]
            state['answer'] = "I encountered an error generating the answer. Please try rephrasing your question."
            state['current_stage'] = 'error'
            return state
    
    def citation_formatting_node(self, state: QueryState) -> QueryState:
        """Format citations and compute confidence score."""
        print(f"[DATA] [CITATION FORMATTING] Formatting citations...")
        
        try:
            citations = []
            for i, doc in enumerate(state['reranked_docs']):
                citation = {
                    'doc_id': i + 1,
                    'content_preview': doc.page_content[:200] + "...",
                    'metadata': doc.metadata if hasattr(doc, 'metadata') else {}
                }
                citations.append(citation)
            
            # Compute confidence based on retrieval quality
            num_docs = len(state['reranked_docs'])
            if num_docs >= 5:
                confidence = 0.9
            elif num_docs >= 3:
                confidence = 0.7
            elif num_docs >= 1:
                confidence = 0.5
            else:
                confidence = 0.2
            
            state['citations'] = citations
            state['confidence_score'] = confidence
            state['current_stage'] = 'citation_formatting'
            
            print(f"[OK] Formatted {len(citations)} citations, Confidence: {confidence:.2f}")
            return state
            
        except Exception as e:
            state['errors'] = state.get('errors', []) + [f"Citation formatting error: {str(e)}"]
            state['citations'] = []
            state['confidence_score'] = 0.0
            state['current_stage'] = 'error'
            return state
    
    # ==================== PUBLIC API ====================
    
    def answer_query(self, student_id: str, query: str, collection_name: str) -> Dict[str, Any]:
        """
        Execute the query processing pipeline.
        
        Args:
            student_id: Unique student identifier
            query: User's question
            collection_name: Qdrant collection to search
        
        Returns:
            Dictionary with answer, citations, and metadata
        """
        initial_state = {
            "student_id": student_id,
            "raw_query": query,
            "collection_name": collection_name,
            "reformulated_query": "",
            "detected_intent": "",
            "detected_filters": {},
            "selected_index_type": "",
            "retrieved_docs": [],
            "reranked_docs": [],
            "answer": "",
            "citations": [],
            "confidence_score": 0.0,
            "errors": [],
            "current_stage": "initialized"
        }
        
        print(f"\n[START] Processing query for student {student_id}")
        print(f"[REGISTRY] Query: '{query}'\n")
        
        final_state = self.graph.invoke(initial_state)
        
        return {
            "answer": final_state.get('answer', ''),
            "citations": final_state.get('citations', []),
            "confidence": final_state.get('confidence_score', 0.0),
            "intent": final_state.get('detected_intent', ''),
            "filters_applied": final_state.get('detected_filters', {}),
            "num_sources": len(final_state.get('reranked_docs', [])),
            "errors": final_state.get('errors', [])
        }
