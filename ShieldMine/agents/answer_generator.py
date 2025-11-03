"""
Answer Generator Agent - Generates final answers using LLM.
"""
from typing import List, Dict, Any
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate


class AnswerGenerator:
    """Generates comprehensive answers from retrieved documents."""
    
    def __init__(self, llm=None):
        """Initialize with LLM."""
        self.llm = llm
    
    def generate(self, question: str, documents: List[Document], 
                query_type: str = 'specific') -> Dict[str, Any]:
        """Generate answer from documents.
        
        Args:
            question: Original user question
            documents: Retrieved and reranked documents
            query_type: Type of query (aggregation/analytical/specific)
            
        Returns:
            Dictionary with answer and metadata
        """
        if not self.llm:
            return {"error": "No LLM configured", "answer": "", "num_sources": 0}
        
        if not documents:
            return {"error": "No documents available", "answer": "", "num_sources": 0}
        
        try:
            # Build context from documents
            context = self._build_context(documents)
            num_docs = len(documents)
            
            # Log what we're working with
            print(f"[STATS] Generating answer from {num_docs} documents (query_type: {query_type})")
            
            # Customize prompt based on query type
            instruction = self._get_instruction(query_type, num_docs)
            
            prompt_template = ChatPromptTemplate.from_template(f"""
            You are an expert mining safety analyst. Answer the question based ONLY on the provided context from mining accident reports.
            
            {instruction}
            
            CRITICAL INSTRUCTIONS:
            1. Use ONLY the information from ALL documents provided below
            2. When asked about a year/period, analyze ALL matching documents (not just a sample)
            3. Count and list ALL relevant incidents found in the context
            4. DO NOT say "only X incidents" if more documents are provided
            5. Pay careful attention to dates, locations, and metadata in EVERY document
            6. Cite document numbers when referencing specific information
            7. If many similar incidents exist, you can summarize patterns but mention the total count
            
            Context (Mining Accident Reports - {{num_docs}} documents provided):
            {{context}}
            
            Question: {{question}}
            
            Answer: Provide a comprehensive answer covering ALL relevant documents in the context above.
            - Start with the TOTAL count of relevant incidents found
            - Include details: years/dates, mine locations, accident types, safety recommendations, regulatory compliance
            - For large result sets, group by patterns but cite specific document numbers as examples
            - Structure clearly with proper counts and statistics
            Only if the context truly doesn't contain information to answer the question, state that clearly.
            """)
            
            formatted_prompt = prompt_template.format(
                context=context, 
                question=question, 
                num_docs=num_docs
            )
            
            response = self.llm.invoke(formatted_prompt)
            
            return {
                "answer": response.content,
                "num_sources": num_docs
            }
            
        except Exception as e:
            print(f"[ERROR] Answer generation error: {str(e)}")
            return {
                "error": f"Answer generation failed: {str(e)}",
                "answer": "",
                "num_sources": len(documents)
            }
    
    def _build_context(self, documents: List[Document]) -> str:
        """Build context string from documents with metadata."""
        context_parts = []
        
        for i, doc in enumerate(documents):
            metadata_info = []
            if hasattr(doc, 'metadata') and doc.metadata:
                if 'date' in doc.metadata:
                    metadata_info.append(f"Date: {doc.metadata['date']}")
                for key in ['state', 'category_name', 'subcategory_name']:
                    if key in doc.metadata:
                        metadata_info.append(f"{key.replace('_', ' ').title()}: {doc.metadata[key]}")
            
            doc_header = f"Document {i+1}"
            if metadata_info:
                doc_header += f" ({', '.join(metadata_info)})"
            
            context_parts.append(f"{doc_header}:\n{doc.page_content}")
        
        return "\n\n".join(context_parts)
    
    def _get_instruction(self, query_type: str, num_docs: int) -> str:
        """Get instruction prefix based on query type."""
        if query_type == 'aggregation':
            return f"""This is an AGGREGATION query requesting ALL matching incidents.
                CRITICAL: List EVERY incident found in the {num_docs} documents below.
                Format: Provide a numbered list with brief details for each, then summary statistics."""
        elif query_type == 'analytical':
            return f"""This is an ANALYTICAL query requesting patterns and trends.
                CRITICAL: Analyze ALL {num_docs} documents to identify common themes, causes, and trends.
                Provide specific examples with document citations."""
        else:
            return """Provide a detailed answer based on the most relevant documents."""
