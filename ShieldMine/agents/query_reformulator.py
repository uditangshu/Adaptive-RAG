import re
from typing import Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq


class QueryReformulator:

    def __init__(self, llm: Optional[ChatGoogleGenerativeAI] = None):
        """Initialize with an LLM instance."""
        self.llm = llm
    
    def reformulate(self, question: str) -> str:
        # First try manual pattern matching (most reliable)
        reformulated = self._manual_reformulation(question)
        if reformulated != question:
            print(f"\n[REFORMULATED QUERY]")
            print(f"   Original: '{question}'")
            print(f"   Expanded: '{reformulated}'\n")
            return reformulated
        
        # Fallback to LLM if available
        if not self.llm:
            print(f"\n[NOTE] No reformulation (no LLM): '{question}'\n")
            return question
        
        try:
            reformulation_prompt = f"""You are a mining safety expert. A user asked this question about mining accidents:

"{question}"

Your task: Reformulate this query to match the EXACT terminology used in Indian mining accident reports.

CRITICAL GUIDELINES:
- Replace user terms with ALL possible synonyms from official accident reports
- Include technical terms, common phrases, and regulatory language
- Keep year/location filters intact
- Output ONLY the reformulated query (no explanation)

KEY TERM MAPPINGS (memorize these):
- "methane" → "gas OR explosive gas OR inflammable gas OR firedamp OR methane OR ignition of gas OR occurrence of gas OR gas explosion OR combustible material"
- "roof" → "fall of roof OR roof fall OR ground fall OR fall of ground OR roof collapse OR ground movement OR caving"
- "equipment" → "machinery OR equipment OR mechanical failure OR apparatus OR device OR vehicle"
- "explosion" → "explosion OR blast OR detonation OR ignition OR combustion"
- "fire" → "fire OR burning OR flame OR combustion OR ignition"
- "collapse" → "collapse OR fall OR caving OR subsidence"

Reformulated query (comprehensive, all synonyms):"""

            response = self.llm.invoke(reformulation_prompt)
            reformulated_llm = response.content.strip()
            
            # Validation: only use if reasonable
            if len(reformulated_llm) < len(question) * 3 and reformulated_llm:
                print(f"\n  LLM REFORMULATED QUERY:")
                print(f"   Original: '{question}'")
                print(f"   Expanded: '{reformulated_llm}'\n")
                return reformulated_llm
            else:
                print(f"\n No reformulation (validation failed): '{question}'\n")
                return question
                
        except Exception as e:
            print(f"\n Reformulation failed: {e}")
            print(f"   Using original: '{question}'\n")
            return question
    
    def _manual_reformulation(self, question: str) -> str:
        """Manual rule-based query expansion with mining terminology."""
        question_lower = question.lower()
        
        term_mappings = {
            'methane-related': 'gas OR explosive gas OR inflammable gas OR firedamp OR methane OR ignition of gas OR occurrence of gas OR gas explosion OR dust gas OR combustible OR dilute gas OR noxious gas OR asphyxiation OR unconscious OR ventilation OR sampling',
            'methane': 'gas OR explosive gas OR inflammable gas OR firedamp OR methane OR ignition of gas OR occurrence of gas OR gas explosion OR dust gas OR combustible OR dilute gas OR noxious gas OR asphyxiation OR unconscious',
            'gas-related': 'gas OR explosive gas OR inflammable gas OR firedamp OR methane OR ignition of gas OR occurrence of gas OR gas explosion OR dust gas OR combustible OR dilute gas OR noxious gas OR asphyxiation OR unconscious OR ventilation',
            'gas': 'gas OR explosive gas OR inflammable gas OR firedamp OR ignition of gas OR occurrence of gas OR dust gas OR combustible OR dilute gas OR noxious',
            'firedamp': 'gas OR explosive gas OR inflammable gas OR firedamp OR ignition of gas OR occurrence of gas',
            
            'roof collapse': 'fall of roof OR roof fall OR ground fall OR fall of ground OR ground movement OR caving OR fall of sides',
            'roof': 'fall of roof OR roof fall OR ground fall OR ground movement',
            
            'equipment failure': 'machinery OR equipment OR mechanical failure OR apparatus OR device',
            'equipment': 'machinery OR equipment OR mechanical OR apparatus',
            
            # Explosion/Fire
            'explosion': 'explosion OR blast OR detonation OR ignition OR explosive OR combustion',
            'fire': 'fire OR burning OR flame OR combustion',
            
            # Other
            'collapse': 'collapse OR fall OR caving OR subsidence',
            'electrocution': 'electricity OR electric shock OR electrocution OR electrical',
            'vehicle': 'transport OR vehicle OR conveyor OR haulage'
        }
        
        # Track if any expansion happened
        expanded = False
        reformulated = question
        
        # Apply mappings (prioritize longer, more specific phrases first)
        sorted_terms = sorted(term_mappings.keys(), key=len, reverse=True)
        
        for term in sorted_terms:
            # Use word boundaries to match whole words/phrases
            pattern = re.compile(r'\b' + re.escape(term) + r'(?:s)?\b', re.IGNORECASE)
            if pattern.search(question_lower):
                # Replace with expanded terms (no parentheses to avoid breaking search)
                reformulated = pattern.sub(term_mappings[term], reformulated, count=1)
                expanded = True
                break  # Only expand the most specific matching term
        
        return reformulated if expanded else question
