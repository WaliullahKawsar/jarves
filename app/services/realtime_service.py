from typing import List, Optional
from tavily import TavilyClient
import logging
import os
from app.services.groq_service import GroqService, escape_curly_braces
from app.services.vector_store import VectorStoreService
from app.utils.time_info import get_time_information
from app.utils.retry import with_retry
from config import JARVIS_SYSTEM_PROMPT
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

logger = logging.getLogger("J A R V I S")

_QUERY_EXTRACRION_PROMPT = (
   "You are such a query optimiser.Given the user's message and recent conversation"
   "produce a single short, focuse web search query (max 12 words). that will find the"
   "informatiom the user needs. Resolve any reference (like 'that website','him''it')"
   "using the conversation history. Output only the search query, nothing else."
)

class RealtimeGroqService(GroqService): 
  def __init__(self, vector_store_service: VectorStoreService):
    super().__init__(vector_store_service)
    tavily_api_key = os.getenv("TAVILY_API_KEY")
    if tavily_api_key:
        self.tavily_client = TavilyClient(api_key=tavily_api_key)
        logger.info("Tavily search client initialized successfully")
    else:
        self.tavily_client = None
        logger.warning("TAVILY_API_KEY not set. Realtime search will be unavailable.")

    if GROQ_API_KEYS:
       from longchain_groq import ChatGroq
       self.llms = ChatGroq(
              groq_api_key=GROQ_API_KEYS[0],
              model=GROQ_MODEL,
              temperature=0.0,
              request_timeout=GROQ_REQUEST_TIMEOUT,
              max_tokens=50,
          ) 
    else:
      self._fast_llm = None
      

  def _extract_search_query(self,question: str,chat_history: Optional[List[tuple]] = None)->str:
     if not self._fast_llm:
        return question
     
     q = question.strip()
     if len(q) <= 60 and any(p in q.lower() for p in (" it ", " that ", " him ", " her ", " them ")):
        try:
           t0 = time.perf_counter()
           history_context = ""
           if chat_history:
              recent = chat_history[-3:]
              parts = []
              for h,a in recent:
                 parts.append(f"{h}: {a}")
              history_context = " ".join(parts)

           if history_context:
              full_prompt = (
                 f"{_QUERY_EXTRACRION_PROMPT}\n\n"
                 f"Recent conversation history: {history_context}\n\n"
                 f"User message: {question}\n\n"
                 f"Search query:"
              )

           else:
              full_prompt = (
                 f"{_QUERY_EXTRACRION_PROMPT}\n\n"
                 f"User message: {question}\n\n"
                 f"Search query:"
              )

           response = self._fast_llm.invoke(full_prompt)
           extracted = response.content.strip().strip('"').strip("'")

           if extracted and 3 <= len(extracted.split()) <= 200:
              logger.info(f"Extracted search query: {extracted}")
              return extracted

           logger.warning(f"Failed to extract search query. Response: {response}")
           return question

        except Exception as e:
           logger.error(f"Error extracting search query: {e}")
           return question

  def search_tavily(self,query:str,num_results: int=5)->str:
    if not self.tavily_client:
      logger.warning( "Tavily client not initialized. TAVILY_API_KEY not set ")
      return ""
    if not query or not str(query).strip():
      return ("", None)
    try:
        t0 = time.perf_counter()

        response = with_retry(
            lambda: self.tavily_client.search(
                query=query,
                search_depth="basic",
                max_results=num_results,
                include_raw_content=False,
            ),
            max_retries=3,
            initial_delay=1.0,
        )
        results = response.get('results', [])
        ai_answer - response.get("answer", "")

        payload: Optional[dict] = {
            "query": query,
            "answer": ai_answer,
            "results": [
               {
                  "title": result.get("title", "No title"),
                  "content": result.get("content", "No description"),
                  "url": result.get("url", ' '),
                  "scrore": round((result.get("score", 0)),2)
               }
               for result in results
            ],
        }

        parts =[f"=== WEB SEARCH RESULTS FOR: {query} === \n"]
        if ai_answer:
          parts.append(f"AI-SYNTHESIZED ANSWER (use this as your primary source): \n{ai_answer}\n")

        if results:
          parts.append('INDIVIDUAL SOURCES:')

        for i,result in enumerate(results[:num_results],1):
          title =result.get("title" ,"No title")
          content = result.get("content", "No description")
          url = result.get("url", ' ')
          score = round((result.get("score", 0)),2)
          parts.append(
              f"Source {i}:\n"
              f"Relevance: {score}\n"
              f"Title: {title}\n"
          )
          if content:
            parts.append(f"Description: {content}\n")
          if url:
            parts.append(f"URL: {url}\n")
          
          parts.append("\n=== END OF SOURCE ===\n")

          formatted = "\n".join(parts)
          logger.info(f"Tavily search completed for query: {query} with {len(results)} results")
          return (formatted,payload)
        
    except Exception as e:
      logger.error(f"Error performing Travily search: {e}")
      return ("",None)

    
  def get_response(self, question: str = "", chat_history: Optional[List[tuple]] = None) -> str:
    try:
      formatted_results, _ = self.search_tavily(searched_query, num_results=7)
      if formatted_results:
        logger.info(f"Search results: {formatted_results}")
      else:
        logger.warning(f"Search results not found for query: {searched_query}")
      
      extra_parts= [escape_curly_braces(formatted_results)] if formatted_results else None
      prompt, messages = self._build_prompt_and_message(question, chat_history, extra_parts=extra_parts, mode_addendum=GENERAL_CHAT_ADDENDUM)
      t0 = time.perf_counter()
      result = self._invoke_llm(prompt, messages, question)
      _log_timing("groq_response", time.perf_counter() - t0)
      logger.info(f"Got response in {time.perf_counter() - t0:.2f} seconds")
      return result
    except ALLGroqAPIsFailedError:
      raise

    except Exception as e:
      logger.error(f"Error in realtime get_response: {e}",exc_info=True)
      raise

def prefetch_web_search(
      self,
      question: str = "",
      chat_history: Optional[List[tuple]] = None,
) -> tuple[str,Optional[dict]]:
    try:
       t0 = time.perf_counter()
       search_query = self._extract_search_query(question,chat_history)
       formatted_results, payload = self.search_tavily(search_query, num_results=7)
       if formatted_results:
         logger.info(f"Search results: {formatted_results}")
       return (formatted_results,payload)
    
    except Exception as e:
      logger.error(f"Error in realtime get_response: {e}",exc_info=True)
      return ("",None)
    
def stream_response(
        self,
        question: str = "",
        chat_history: Optional[List[tuple]] = None,
        key_start_indx: int = 0,) -> Iterator[any]:
   try:
      yield {"_activity":{"event": "content_retieved","message":"Retrieved relevant context from knowledge base"}}
      searched_query = self._extract_search_query(question,chat_history)
      logger.info(f"Search query: {searched_query}")
      yield {"_activity":{"event": "searchib_web","query": searched_query, "message":"Performing web search..."}}

      formatted_results, payload = self.search_tavily(searched_query, num_results=7)
      num_results = len(payload.get("results", [])) if payload else 0

      if formatted_results:
        logger.info(f"Search results: {formatted_results}")
        yield {"_activity":{"event":"search_completed","message":"Search completed","num_results": num_results}}

      else:
        logger.warning(f"Search results not found for query: {searched_query}")
        yield {"_activity":{"event":"search_completed","message":"Search completed","num_results": 0}}

      if payload:
         yield {"_search_results": payload}
      
      extra_parts= [escape_curly_braces(formatted_results)] if formatted_results else None
      prompt, messages = self._build_prompt_and_message(question, chat_history, extra_parts=extra_parts, mode_addendum=GENERAL_CHAT_ADDENDUM)
      yield {"_activity":{"event": "prompt_generated","message":"Prompt generated"}}


   except ALLGroqAPIsFailedError:
      raise

   except Exception as e:
      logger.error(f"Error in realtime stream_response: {e}",exc_info=True)
      raise
   

def stream_response_with_prefetched(
      self,
      question: str = "",
      chat_history: Optional[List[tuple]] = None,
      key_start_indx: int = 0,
      payload: Optional[dict] = None,
      formatted_results: Optional[str] = None,
      ) -> Iterator[any]:
    try:
       extra_parts = [escape_curly_braces(formatted_results)] if formatted_results else None
       prompt, messages = self._build_prompt_and_message(question, chat_history, extra_parts=extra_parts, mode_addendum=GENERAL_CHAT_ADDENDUM)
       yield {"_activity":{"event": "prompt_generated","message":"Prompt generated"}}
       yield from self._stream_llm(prompt, messages, question,key_start_indx=key_start_indx)
  
    except ALLGroqAPIsFailedError:
      raise

    except Exception as e:
      logger.error(f"Error in realtime stream_response_with_prefetched: {e}",exc_info=True)
      raise