"""
RAG (Retrieval-Augmented Generation) system components.
"""
import pandas as pd
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from .text_splitter import SimpleRecursiveTextSplitter
from .embeddings_cache import EmbeddingsCache
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
# CrossEncoder will be imported lazily in load_models to avoid importing torch unless needed
import warnings

warnings.filterwarnings("ignore")


class DocumentProcessor:
    """Handles document creation and processing for RAG system."""
    
    def __init__(self, chunk_size: int = 300, chunk_overlap: int = 80):
        """Initialize with optimized chunking parameters.
        
        Smaller chunks (500 tokens) improve retrieval precision.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = SimpleRecursiveTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " "]
        )
    
    def create_documents_from_csv(self, df: pd.DataFrame) -> List[Document]:
        """Create semantically chunked documents from CSV data.
        
        Creates multiple chunks per incident for better retrieval:
        - Chunk 0: Overview (date, location, victim info)
        - Chunk 1: Detailed description
        - Chunk 2: Causes and recommendations
        """
        documents = []
        
        try:
            rows = df.to_dict('records')
            
            for idx, row in enumerate(rows):
                base_metadata = {"source": "csv", "row_id": idx}
                
                # Extract key metadata for filtering
                if 'Date' in df.columns and pd.notna(row.get('Date')):
                    base_metadata['date'] = str(row['Date'])
                    # Extract year if possible
                    try:
                        year = pd.to_datetime(row['Date']).year
                        base_metadata['year'] = str(year)
                    except:
                        pass
                
                for col in ['State', 'District', 'Category Name', 'Subcategory Name', 'Mine']:
                    if col in df.columns and pd.notna(row.get(col)):
                        base_metadata[col.lower().replace(' ', '_')] = str(row[col])
                
                # Chunk 0: Overview (for quick filtering) - ENHANCED with category keywords
                overview_parts = []
                overview_fields = ['Date', 'State', 'District', 'Mine', 'Owner', 'Victim Name', 
                                 'Age', 'Gender', 'Job', 'Persons Killed', 'Category Name', 'Subcategory Name']
                
                for col in overview_fields:
                    if col in df.columns and pd.notna(row.get(col)):
                        overview_parts.append(f"{col}: {row[col]}")
                
                if overview_parts:
                    overview_content = "INCIDENT OVERVIEW\n" + "\n".join(overview_parts)
                    overview_metadata = base_metadata.copy()
                    overview_metadata['chunk_type'] = 'overview'
                    overview_metadata['chunk_id'] = 0
                    documents.append(Document(page_content=overview_content, metadata=overview_metadata))
                
                # Chunk 1: COMPLETE Description (includes categories + description + suggestions for better retrieval)
                if 'Description' in df.columns and pd.notna(row.get('Description')):
                    description = str(row['Description'])
                    if len(description) > 50:  # Only if substantial
                        # Build comprehensive searchable content
                        content_parts = []
                        
                        # Add category information for better keyword matching
                        if 'Category Name' in df.columns and pd.notna(row.get('Category Name')):
                            content_parts.append(f"ACCIDENT CATEGORY: {row['Category Name']}")
                        if 'Subcategory Name' in df.columns and pd.notna(row.get('Subcategory Name')):
                            content_parts.append(f"SUBCATEGORY: {row['Subcategory Name']}")
                        
                        # Add main description
                        content_parts.append(f"\nINCIDENT DESCRIPTION:\n{description}")
                        
                        if 'Suggestions' in df.columns and pd.notna(row.get('Suggestions')):
                            suggestions_text = str(row['Suggestions'])
                            if len(suggestions_text) > 50:
                                content_parts.append(f"\nSAFETY RECOMMENDATIONS:\n{suggestions_text}")
                        
                        desc_content = "\n".join(content_parts)
                        desc_metadata = base_metadata.copy()
                        desc_metadata['chunk_type'] = 'description'
                        desc_metadata['chunk_id'] = 1
                        
                        # Split long descriptions
                        if len(desc_content) > self.chunk_size * 1.5:  # Allow larger chunks for comprehensive content
                            desc_chunks = self.text_splitter.split_text(desc_content)
                            for i, chunk in enumerate(desc_chunks):
                                chunk_meta = desc_metadata.copy()
                                chunk_meta['chunk_id'] = f"1.{i}"
                                documents.append(Document(page_content=chunk, metadata=chunk_meta))
                        else:
                            documents.append(Document(page_content=desc_content, metadata=desc_metadata))
                
                # Chunk 2: Causes and Recommendations (for analytical queries)
                cause_parts = []
                cause_fields = ['Cause Factor', 'Suggestions', 'Preventive Steps', 'Root Cause']
                
                for col in cause_fields:
                    if col in df.columns and pd.notna(row.get(col)):
                        cause_parts.append(f"{col}: {row[col]}")
                
                if cause_parts:
                    cause_content = "CAUSES AND RECOMMENDATIONS\n" + "\n".join(cause_parts)
                    cause_metadata = base_metadata.copy()
                    cause_metadata['chunk_type'] = 'causes'
                    cause_metadata['chunk_id'] = 2
                    documents.append(Document(page_content=cause_content, metadata=cause_metadata))
            
            return documents
        except Exception as e:
            print(f"Error creating documents: {str(e)}")
            return []


class RAGBuilder:
    """Builds and manages the RAG system components."""
    
    def __init__(self):
        self.documents = []
        self.bm25_retriever = None
        self.vector_retriever = None
        self.ensemble_retriever = None
        self.reranker = None
        self.llm = None
        self.embeddings = None
        self.cache = EmbeddingsCache()
        self.current_df = None
        self.embedding_model_name = None
        self.rerank_top_k = 5  # Default, can be overridden
        self.full_df = None  # Store full dataframe for metadata filtering
    
    def load_models(self, embedding_model: str, reranker_model: str, 
                   gemini_api_key: Optional[str] = None, use_gemini: bool = False):
        """Load embedding and reranking models."""
        try:
            self.embedding_model_name = embedding_model
            if use_gemini and gemini_api_key:
                self.embeddings = GoogleGenerativeAIEmbeddings(
                    model="models/embedding-001",
                    google_api_key=gemini_api_key
                )
            else:
                self.embeddings = HuggingFaceEmbeddings(
                    model_name=embedding_model,
                    model_kwargs={'device': 'cpu'},
                    encode_kwargs={'normalize_embeddings': True}
                )
            # Lazy import to avoid torch import unless needed
            try:
                from sentence_transformers import CrossEncoder
                self.reranker = CrossEncoder(reranker_model)
            except Exception:
                self.reranker = None
            return True
        except Exception as e:
            print(f"Error loading models: {str(e)}")
            return False
    
    def build_retrievers(self, documents: List[Document], bm25_k: int = 10, 
                        vector_k: int = 10, bm25_weight: float = 0.5, df: Optional[pd.DataFrame] = None):
        """Build BM25, vector, and ensemble retrievers with caching support."""
        try:
            # Store full dataframe for metadata filtering
            self.full_df = df
            
            # Always build BM25 retriever (lightweight, no caching needed)
            self.bm25_retriever = BM25Retriever.from_documents(documents, k=bm25_k)
            
            # Try to load vectorstore from cache
            vectorstore = None
            cached_docs = None
            
            if df is not None and self.embedding_model_name:
                vectorstore, cached_docs = self.cache.load_vectorstore(df, self.embedding_model_name)
            
            # Build vectorstore if not cached
            if vectorstore is None:
                print("[PROCESS] Building new vector embeddings (this may take a moment)...")
                vectorstore = FAISS.from_documents(documents, self.embeddings)
                
                # Save to cache
                if df is not None and self.embedding_model_name:
                    self.cache.save_vectorstore(vectorstore, documents, df, self.embedding_model_name)
            else:
                print("[FAST] Using cached embeddings - instant startup!")
            
            self.vector_retriever = vectorstore.as_retriever(search_kwargs={"k": vector_k})
            self.documents = documents
            
            # Create ensemble retriever using custom implementation
            from .ensemble_retriever import EnsembleRetriever
            vector_weight = 1.0 - bm25_weight
            self.ensemble_retriever = EnsembleRetriever(
                retrievers=[self.bm25_retriever, self.vector_retriever],
                weights=[bm25_weight, vector_weight]
            )
            
            return True
        except Exception as e:
            print(f"Error building retrievers: {str(e)}")
            return False
    
    def _create_fallback_ensemble(self, bm25_weight: float):
        """Create fallback ensemble retriever when EnsembleRetriever is not available."""
        class CombinedRetriever:
            def __init__(self, bm25, vector, weight):
                self.bm25_retriever = bm25
                self.vector_retriever = vector
                self.bm25_weight = weight
                
            def invoke(self, query):
                bm25_docs = self.bm25_retriever.invoke(query)
                vector_docs = self.vector_retriever.invoke(query)
                
                # Combine and deduplicate
                combined = {}
                for doc in bm25_docs:
                    combined[doc.page_content] = (doc, self.bm25_weight)
                for doc in vector_docs:
                    if doc.page_content in combined:
                        combined[doc.page_content] = (doc, combined[doc.page_content][1] + (1 - self.bm25_weight))
                    else:
                        combined[doc.page_content] = (doc, 1 - self.bm25_weight)
                
                # Sort by score and return
                sorted_docs = sorted(combined.values(), key=lambda x: x[1], reverse=True)
                return [doc for doc, _ in sorted_docs]
        
        return CombinedRetriever(self.bm25_retriever, self.vector_retriever, bm25_weight)
    
    def setup_llm(self, api_key: str, model_name: str, use_gemini: bool = True):
        """Setup the language model with increased token limit for comprehensive responses.
        
        Args:
            api_key: API key (Gemini or Groq)
            model_name: Model name (e.g., 'gemini-2.0-flash-exp' or 'llama-3.1-8b-instant')
            use_gemini: If True, use Gemini; if False, use Groq
        """
        try:
            if use_gemini:
                self.llm = ChatGoogleGenerativeAI(
                    google_api_key=api_key,
                    model=model_name,
                    temperature=0.1,
                    max_output_tokens=8192  # Gemini supports very high limits
                )
            else:
                self.llm = ChatGroq(
                    groq_api_key=api_key,
                    model_name=model_name,
                    temperature=0.1,
                    max_tokens=4096
                )
            return True
        except Exception as e:
            print(f"Error setting up LLM: {str(e)}")
            return False
    
    def reformulate_query(self, question: str) -> str:
        """Use LLM to reformulate query with mining-specific terminology.
        
        The LLM understands context and can translate user terms to document terminology.
        """
        if not self.llm:
            return question
        
        try:
            reformulation_prompt = f"""You are a mining safety expert. A user asked this question about mining accidents:

"{question}"

Your task: Reformulate this query to match the terminology commonly used in mining accident reports.

Guidelines:
- Replace generic terms with mining-specific terminology
- Add relevant synonyms that might appear in accident reports
- Keep the original intent and filters (years, locations)
- Be concise - output only the reformulated query

Examples:
- "methane accidents" → "gas accidents OR explosive gas OR firedamp OR methane explosion"
- "roof collapse" → "fall of roof OR roof fall OR ground fall"
- "equipment failure" → "machinery failure OR equipment malfunction OR mechanical failure"

Reformulated query:"""

            response = self.llm.invoke(reformulation_prompt)
            reformulated = response.content.strip()
            
            # Only use reformulation if it's reasonable (not too long, no weird stuff)
            if len(reformulated) < len(question) * 3 and reformulated:
                print(f"[LLM] Query reformulated: '{question}' → '{reformulated}'")
                return reformulated
            else:
                return question
                
        except Exception as e:
            print(f"[WARNING] Query reformulation failed: {e}")
            return question
    
    def classify_query(self, question: str) -> Dict[str, Any]:
        """Classify query to determine optimal retrieval strategy.
        
        Returns:
            dict with 'type' (aggregation/specific/analytical) and 'filters' (metadata filters)
        """
        question_lower = question.lower()
        
        # Detect aggregation queries (wants ALL matching results)
        aggregation_keywords = ['all', 'list', 'how many', 'total', 'count', 'every', 'each']
        is_aggregation = any(keyword in question_lower for keyword in aggregation_keywords)
        
        # Detect analytical queries (wants patterns/trends)
        analytical_keywords = ['why', 'trend', 'pattern', 'common', 'analysis', 'compare', 'most frequent']
        is_analytical = any(keyword in question_lower for keyword in analytical_keywords)
        
        # Extract metadata filters from query
        filters = {}
        
        # Extract year from query
        import re
        year_match = re.search(r'\b(19\d{2}|20\d{2})\b', question)
        if year_match:
            filters['year'] = year_match.group(1)
        
        # Extract state names (common mining states)
        states = ['queensland', 'new south wales', 'victoria', 'western australia', 'south australia', 
                 'tasmania', 'northern territory']
        for state in states:
            if state in question_lower:
                filters['state'] = state.title()
                break
        
        # Determine query type
        if is_aggregation:
            query_type = 'aggregation'
            recommended_k = 50  # Retrieve many documents
        elif is_analytical:
            query_type = 'analytical'
            recommended_k = 30  # Retrieve diverse sample
        else:
            query_type = 'specific'
            recommended_k = 10  # Retrieve focused results
        
        return {
            'type': query_type,
            'filters': filters,
            'recommended_k': recommended_k,
            'is_aggregation': is_aggregation,
            'is_analytical': is_analytical
        }
    
    def apply_metadata_filters(self, documents: List[Document], filters: Dict[str, str]) -> List[Document]:
        """Filter documents based on metadata criteria."""
        if not filters:
            return documents
        
        filtered_docs = []
        for doc in documents:
            if not hasattr(doc, 'metadata') or not doc.metadata:
                continue
            
            match = True
            for key, value in filters.items():
                if key in doc.metadata:
                    if str(doc.metadata[key]).lower() != str(value).lower():
                        match = False
                        break
            
            if match:
                filtered_docs.append(doc)
        
        return filtered_docs if filtered_docs else documents  # Fallback to all if no matches
    
    def rebuild_retriever_with_filters(self, filters: Dict[str, str], bm25_k: int = 50, vector_k: int = 50) -> bool:
        """Rebuild retrievers with pre-filtered dataframe for targeted queries.
        
        This dramatically improves accuracy for queries like "all 2021 accidents" by:
        1. Filtering dataframe to only 2021 rows
        2. Building retriever on just those rows
        3. Guaranteeing all matching incidents are retrieved
        """
        if not filters or self.full_df is None:
            return False
        
        try:
            # Filter dataframe based on detected filters
            filtered_df = self.full_df.copy()
            
            if 'year' in filters:
                year = int(filters['year'])
                # Try multiple date columns
                if 'Date' in filtered_df.columns:
                    filtered_df['Year'] = pd.to_datetime(filtered_df['Date'], errors='coerce').dt.year
                    filtered_df = filtered_df[filtered_df['Year'] == year]
                elif 'Year' in filtered_df.columns:
                    filtered_df = filtered_df[filtered_df['Year'] == year]
            
            if 'state' in filters:
                state = filters['state']
                if 'State' in filtered_df.columns:
                    filtered_df = filtered_df[filtered_df['State'].str.lower() == state.lower()]
            
            # Check if we got meaningful results
            if len(filtered_df) == 0:
                print("[WARNING] No documents match filters, using full dataset")
                return False
            
            print(f"[FILTER] Pre-filtered dataset: {len(filtered_df)} incidents (from {len(self.full_df)} total)")
            
            # Create new documents from filtered dataframe
            from .rag_system import DocumentProcessor
            doc_processor = DocumentProcessor()
            filtered_documents = doc_processor.create_documents_from_csv(filtered_df)
            
            if not filtered_documents:
                return False
            
            # Rebuild BM25 retriever with filtered docs
            self.bm25_retriever = BM25Retriever.from_documents(filtered_documents, k=bm25_k)
            
            # Rebuild vector retriever with filtered docs (no caching for filtered sets)
            vectorstore = FAISS.from_documents(filtered_documents, self.embeddings)
            self.vector_retriever = vectorstore.as_retriever(search_kwargs={"k": vector_k})
            
            # Rebuild ensemble using custom implementation
            from .ensemble_retriever import EnsembleRetriever
            self.ensemble_retriever = EnsembleRetriever(
                retrievers=[self.bm25_retriever, self.vector_retriever],
                weights=[0.5, 0.5]
            )
            
            # Update stored documents
            self.documents = filtered_documents
            
            return True
            
        except Exception as e:
            print(f"Error rebuilding with filters: {str(e)}")
            return False
    
    def rerank_documents(self, query: str, documents: List[Document], top_k: int = 5) -> List[Document]:
        """Rerank documents using cross-encoder."""
        if not documents or not self.reranker:
            return documents[:top_k]
        
        try:
            pairs = [(query, doc.page_content) for doc in documents]
            scores = self.reranker.predict(pairs)
            doc_score_pairs = list(zip(documents, scores))
            doc_score_pairs.sort(key=lambda x: x[1], reverse=True)
            return [doc for doc, score in doc_score_pairs[:top_k]]
        except Exception as e:
            print(f"Reranking failed: {str(e)}")
            return documents[:top_k]
    
    def answer_question(self, question: str, rerank_top_k: int = None) -> Dict[str, Any]:
        """Answer question using adaptive retrieval strategy.
        
        Strategy adapts based on query type:
        - Aggregation: Pre-filter data, return ALL matches
        - Analytical: Moderate filtering, diverse sample
        - Specific: Focused retrieval, top results only
        """
        try:
            # Use LLM agent to reformulate query with domain terminology
            reformulated_question = self.reformulate_query(question)
            
            # Classify query to determine strategy
            query_info = self.classify_query(question)
            
            # Adaptive rerank_top_k based on query type
            if rerank_top_k is None:
                if query_info['type'] == 'aggregation':
                    rerank_top_k = 100  # Return essentially all retrieved docs
                elif query_info['type'] == 'analytical':
                    rerank_top_k = 40
                else:
                    rerank_top_k = 10
            
            # Retrieve documents using reformulated query (no rebuilding - keep it fast!)
            retrieved_docs = self.ensemble_retriever.invoke(reformulated_question)
            print(f"[STATS] Retrieved {len(retrieved_docs)} documents from ensemble")
            
            # Apply metadata filtering for targeted results
            retriever_rebuilt = False
            if query_info['filters']:
                print(f"[SEARCH] Filtering by: {query_info['filters']}")
                filtered_docs = self.apply_metadata_filters(retrieved_docs, query_info['filters'])
                if filtered_docs:
                    retrieved_docs = filtered_docs
                    print(f"[OK] Filtered to {len(retrieved_docs)} matching documents")
            
            # Adaptive reranking based on query type
            if query_info['type'] == 'aggregation':
                # For aggregation: Return ALL filtered docs (no aggressive reranking)
                # Only rerank if we have way too many
                if len(retrieved_docs) <= 50:
                    # Return all - no reranking needed
                    reranked_docs = retrieved_docs
                    print(f"[OK] Returning ALL {len(reranked_docs)} filtered docs (no reranking)")
                else:
                    # Too many docs, light reranking to top 50
                    reranked_docs = self.rerank_documents(question, retrieved_docs, 50)
                    print(f"[FAST] Light reranking to top {len(reranked_docs)} docs")
            elif query_info['type'] == 'analytical':
                # Moderate reranking for diverse sample
                reranked_docs = self.rerank_documents(question, retrieved_docs, min(40, len(retrieved_docs)))
                print(f"[FAST] Reranked to top {len(reranked_docs)} docs for analysis")
            else:
                # Specific queries: aggressive reranking to top results
                reranked_docs = self.rerank_documents(question, retrieved_docs, min(rerank_top_k, len(retrieved_docs)))
                print(f"[FAST] Reranked to top {len(reranked_docs)} docs")
            
            # Build context with metadata to help LLM understand dates/years
            context_parts = []
            for i, doc in enumerate(reranked_docs):
                metadata_info = []
                if hasattr(doc, 'metadata') and doc.metadata:
                    # Extract date/year if available
                    if 'date' in doc.metadata:
                        metadata_info.append(f"Date: {doc.metadata['date']}")
                    # Extract other relevant metadata
                    for key in ['state', 'category_name', 'subcategory_name']:
                        if key in doc.metadata:
                            metadata_info.append(f"{key.replace('_', ' ').title()}: {doc.metadata[key]}")
                
                doc_header = f"Document {i+1}"
                if metadata_info:
                    doc_header += f" ({', '.join(metadata_info)})"
                
                context_parts.append(f"{doc_header}:\n{doc.page_content}")
            
            context = "\n\n".join(context_parts)
            num_docs = len(reranked_docs)
            
            # Customize prompt based on query type
            if query_info['type'] == 'aggregation':
                instruction_prefix = f"""This is an AGGREGATION query requesting ALL matching incidents.
                CRITICAL: List EVERY incident found in the {num_docs} documents below.
                Format: Provide a numbered list with brief details for each, then summary statistics."""
            elif query_info['type'] == 'analytical':
                instruction_prefix = f"""This is an ANALYTICAL query requesting patterns and trends.
                CRITICAL: Analyze ALL {num_docs} documents to identify common themes, causes, and trends.
                Provide specific examples with document citations."""
            else:
                instruction_prefix = """Provide a detailed answer based on the most relevant documents."""
            
            prompt_template = ChatPromptTemplate.from_template(f"""
            You are an expert mining safety analyst. Answer the question based ONLY on the provided context from mining accident reports.
            
            {instruction_prefix}
            
            CRITICAL INSTRUCTIONS:
            1. Use ONLY the information from ALL documents provided below
            2. When asked about a year/period, analyze ALL matching documents (not just a sample)
            3. Count and list ALL relevant incidents found in the context
            4. DO NOT say "only X incidents" if more documents are provided
            5. Pay careful attention to dates, locations, and metadata in EVERY document
            6. Cite document numbers when referencing specific information
            7. If many similar incidents exist, you can summarize patterns but mention the total count
            
            Context (Mining Accident Reports - {num_docs} documents provided):
            {context}
            
            Question: {question}
            
            Answer: Provide a comprehensive answer covering ALL relevant documents in the context above.
            - Start with the TOTAL count of relevant incidents found
            - Include details: years/dates, mine locations, accident types, safety recommendations, regulatory compliance
            - For large result sets, group by patterns but cite specific document numbers as examples
            - Structure clearly with proper counts and statistics
            Only if the context truly doesn't contain information to answer the question, state that clearly.
            """)
            
            formatted_prompt = prompt_template.format(context=context, question=question, num_docs=num_docs)
            answer = self.llm.invoke(formatted_prompt)
            
            return {
                "answer": answer.content,
                "source_documents": reranked_docs,
                "num_sources": len(reranked_docs),
                "query_type": query_info['type'],
                "filters_applied": query_info['filters'],
                "retriever_rebuilt": retriever_rebuilt,
                "strategy": "adaptive_prefiltering" if retriever_rebuilt else "standard_retrieval"
            }
        except Exception as e:
            return {"error": f"Error answering question: {str(e)}"}
