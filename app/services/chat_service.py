import json
import logging
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Dict, Iterator, Union
import uuid
from concurrent.futures import TimeoutError as FutureTimeoutError

from attr import has
from langchain_core.messages import ChatMessage

from config import CHATS_DATA_DIR,MAX_CHAT_HISTORY_TURNS,GROQ_API_KEYS
from app.models import chatMessage, ChatHistory
from app.services.groq_service import GroqService
from app.services.realtime_service import RealtimeGroqService
from app.services.brain_service import BrainService

logger = logging.getLogger("J.A.R.V.I.S")

JARVIS_BRAIN_SEARCH_TIMEOUT = 15
JARVIS_SEARCH_TIMEOUT = 10
SAVE_EVERY_N_CHUNKS = 5


def get_next_key_pair(num_keys: int, need_brain: bool = False) -> tuple:
    if num_keys == 0:
        return (None, None)
    if num_keys == 1:
        return (0, 0)
    if need_brain:
        brain_idx = random.randint(0, num_keys - 1)
        chat_idx = (brain_idx + 1) % num_keys
        return (brain_idx, chat_idx)
    else:
        return (None, random.randint(0, num_keys - 1))


class ChatService:
    def __init__(self,groq_service: GroqService,realtime_service: RealtimeGroqService = None, brain_service: BrainService = None):
      
      self.groq_service = groq_service
      self.realtime_service = realtime_service
      self.brain_service = BrainService() if brain_service is None else brain_service
      self.sessions: Dict[str,List[ChatMessage]] = {}
      self._save_lock = threading.Lock()
    
    def load_session_from_disk(self,session_id: str) -> bool:

      safe_session_id = session_id.replace("-", "").replace(" ", "_")
      filename = f"chat_{safe_session_id}.json"
      filepath = CHATS_DATA_DIR / filename

      if not filepath.exists():
          return False

      try:
          with open(filepath, "r", encoding="utf-8") as f:
              chat_dict = json.load(f)
              
          messages = []
          for msg in chat_dict.get("messages", []):
             if not isinstance(msg, dict):
                continue
             role = msg.get("role")
             content = msg.get("content")
             if role is None or content is None:
                continue
             role = role if role in ["user", "assistant"] else "user"
             content = content if isinstance(content, str) else (content or "")
             messages.append(ChatMessage(role=role, content=content))
          self.sessions[session_id] = messages
          return True
      except Exception as e:
          logger.error(f"Failed to load session from disk: {e}")
          return False
      
    def validate_session_id(self,session_id: str) -> bool:
      
      if not session_id or not session_id.strip():
        return False
      if "\0" in session_id:
        return False
      if ".." in session_id or "/" in session_id or "\\" in session_id:
        return False
      if len(session_id) > 255:
        return False
      return True
    

    def get_or_create_session(self,session_id: Optional[str] = None) -> str:
        t0 = time.perf_counter()
        if not session_id:
            new_session_id = str(uuid.uuid4())
            self.sessions[new_session_id] = []
            logger.info(f"Created new session: {new_session_id}")
            return new_session_id
        
        if not self.validate_session_id(session_id):
            raise ValueError(f"Invalid session_id format: {session_id}. Session ID must be non-empty, not contain traversal characters, and be under 255 characters.")
        
        if session_id in self.sessions:
            logger.info(f"[TIMING] season_get_or_create_session: {time.perf_counter() - t0}")
            return session_id
  
        
        if self.load_session_from_disk(session_id):
          logger.info(f"[TIMING] season_get_or_create_session: {time.perf_counter() - t0}")
          return session_id
        
        self.sessions[session_id] = []
        logger.info(f"[TIMING] season_get_or_create_session: {time.perf_counter() - t0}")
        return session_id
    
    def add_message(self, session_id: str, role: str,content : str):
      if session_id not in self.sessions:
        self.sessions[session_id] = []
      self.sessions[session_id].append(chatMessage(role=role, content=content))

    def get_chat_history(self , session_id: str) -> List[chatMessage]:
      return self.sessions.get (session_id, ())
    
    def format_history_for_llm(self,session_id: str, exclude_last : bool = False) -> List[tuple]:
      messages = self.sessions.get(session_id)
      history = []
      messages_to_process = messages[:-1] if exclude_last and messages else messages
      i= 0
      while i < len(messages_to_process) - 1:
        user_msg = messages_to_process[i]
        ai_msg = messages_to_process[i+1]
        if user_msg.role == "user" and ai_msg.role == "assistant":
          history.append((user_msg.content, ai_msg.content))
          i += 2
        else:
          i += 1

      if len(history) > MAX_CHAT_HISTORY_TURNS:
        history = history[-MAX_CHAT_HISTORY_TURNS:]
      return history
    
    def process_message(self, session_id: str, user_message: str) -> str:
        self.add_message( session_id, "user", user_message)
        chat_history = self.format_history_for_llm(session_id, exclude_last=True)
        logger.info(f"[GENERAL] History pairs semt to LLM %d", len(chat_history))
        _, chat_idx = get_next_key_pair(len(GROQ_API_KEYS), need_brain = False)

        response = self.groq_service.response(question=user_message, chat_history=chat_history, key_start_indx=chat_idx)
        self.add_message(session_id, "assistant", response)
        return response
    def process_message_realtime(self, session_id: str, user_message: str) -> str:
       if not self.realtime_service:
         raise ValueError("Realtime service is not configured.")
       self.add_message(session_id, "user", user_message)
       chat_history = self.format_history_for_llm(session_id, exclude_last=True)
       response = self.realtime_service.get_response(question=user_message, chat_history=chat_history)
       self.add_message(session_id, "assistant", response)
       return response
    
    def process_realtime_message(self, session_id: str, user_message: str) -> Iterator[Union[str, Dict[str, any]]]:
      logger.info(f"[GENERAL-STREAM] Session: {session_id} | User: {user_message[:120]}")
      self.add_message(session_id, "user", user_message)
      self.add_message(session_id, "assistant", "")
      chat_history = self.format_history_for_llm(session_id, exclude_last=True)
      logger.info(f"[GENERAL-STEAM] History pairs semt to LLM %d", len(chat_history))

      yield {"_activity" : {"event": "query_detected", "message": user_message}}
      yield {"_activity" : {"event": "routing", "route": "general"}}
      yield {"_activity" : {"event": "streaming_started", "route": "general"}}

      _, chat_idx = get_next_key_pair(len(GROQ_API_KEYS), need_brain = False)
      chunk_count = 0
      t0= time.perf_counter()
      try:
         for chunk in self.groq_service.stream_response(question=user_message, chat_history=chat_history, key_start_indx=chat_idx):
            if isinstance(chunk, str):
               yield chunk
               continue
            if chunk_count == 0:
               elapsed_ms = int((time.perf_counter() - t0) * 1000)
               yield {"_activity" : {"event": "first_chunk", "route": "general","elapsed_ms": elapsed_ms}}
            chunk_count += 1
            if chunk_count % SAVE_EVERY_N_CHUNKS == 0:
               self.save_chat_session(session_id, log_timing=False)
            yield chunk
      finally:
         final_response = self.sessions[session_id][-1].content
         logger.info(f"[GENERAL-STEAM] Final response: {final_response}")
         self.save_chat_session(session_id)

    def process_realtime_message_realtime(self, session_id: str, user_message: str) -> Iterator[Union[str, Dict[str, any]]]:
        if not self.realtime_service:
            raise ValueError("Realtime service is not configured.")
        self.add_message(session_id, "user", user_message)
        self.add_message(session_id, "assistant", "")
        chat_history = self.format_history_for_llm(session_id, exclude_last=True)
        logger.info(f"[GENERAL-STEAM] History pairs sent to LLM: {len(chat_history)}")

        yield {"_activity" : {"event": "query_detected", "message": user_message}}
        yield {"_activity" : {"event": "routing", "route": "general"}}
        yield {"_activity" : {"event": "streaming_started", "route": "general"}}

        _, chat_idx = get_next_key_pair(len(GROQ_API_KEYS), need_brain = False)
        chunk_count = 0
        t0 = time.perf_counter()
        try:
            for chunk in self.realtime_service.stream_response(question=user_message, chat_history=chat_history):
                if isinstance(chunk, str):
                    yield chunk
                    continue
                if chunk_count == 0:
                    elapsed_ms = int((time.perf_counter() - t0) * 1000)
                    yield {"_activity" : {"event": "first_chunk", "route": "general","elapsed_ms": elapsed_ms}}
                chunk_count += 1
                if chunk_count % SAVE_EVERY_N_CHUNKS == 0:
                    self.save_chat_session(session_id, log_timing=False)
                yield chunk

        finally:
            final_response = self.sessions[session_id][-1].content
            logger.info(f"[GENERAL-STEAM] Final response: {final_response}")
            self.save_chat_session(session_id)


    def process_jarvis_message_stream(self, session_id: str, user_message: str) -> Iterator[Union[str, Dict[str, any]]]:
       logger.info(f"[GENERAL-STREAM] Session: {session_id} | User: {user_message[:120]}")
       self.add_message(session_id, "user", user_message)
       self.add_message(session_id, "assistant", "")
       chat_history = self.format_history_for_llm(session_id, exclude_last=True)

       yield {"_activity" : {"event": "query_detected", "message": user_message}}

       try:
           brain_idx, chat_idx = get_next_key_pair(len(GROQ_API_KEYS), need_brain = True)
       except Exception as e:
           logger.error(f"Error getting key pair: {e}")
           brain_idx, chat_idx = 0, 0

       query_type = "realtime"
       reasoning = "Default to realtime"
       brain_elapsed_ms = 0
       formatted_results = ""
       search_payload = None

       def _run_brain():
           try:
               if self.brain_service and brain_idx is not None:
                   qt, r, ms = self.brain_service.run_brain(question=user_message, chat_history=chat_history, key_start_indx=brain_idx)
                   return qt, r, ms
           except Exception as e:
               logger.error(f"Brain error: {e}")
           return ("realtime", "No brain service", 0)
       
       def _run_search():
           try:
               if self.realtime_service:
                   return self.realtime_service.web_search(user_message, chat_history)
           except Exception as e:
               logger.error(f"Search error: {e}")
           return ("",None)
       
       with ThreadPoolExecutor(max_workers=2) as executor:
          future_brain = executor.submit(_run_brain)
          future_search = executor.submit(_run_search)

          try:
             query_type, reasoning, brain_elapsed_ms = future_brain.result(timeout = JARVIS_BRAIN_SEARCH_TIMEOUT)
          except FutureTimeoutError:
             logger.warning(f"[GENERAL-STEAM] Brain query timed out after {JARVIS_BRAIN_SEARCH_TIMEOUT} seconds.")
          except Exception as e:
             logger.error(f"Brain result error: {e}")
          if query_type == "general":
             formatted_results, search_payload = "", None
          else:
             try:
                formatted_results, search_payload = future_search.result(timeout = JARVIS_SEARCH_TIMEOUT)
             except FutureTimeoutError:
                logger.warning(f"[GENERAL-STEAM] Search query timed out after {JARVIS_SEARCH_TIMEOUT} seconds.")
             except Exception as e:
                logger.error(f"Search result error: {e}")
          logger.info(f"[GENERAL-STEAM] Brain query type: {query_type}")

          yield {"_activity" : {"event": "decision", "query_type": query_type}, "reasoning": reasoning, "brain_elapsed_ms": brain_elapsed_ms}
          yield {"_activity" : {"event": "routing", "route": query_type}}
          if query_type == "realtime" and  search_payload:
             yield {"_search_result": search_payload}
          yield {"_activity" : {"event": "streaming_started", "route": query_type}}

          chunk_count = 0
          t0 = time.perf_counter()
          try:         
              if query_type == "general":
                stream = self.groq_service.stream_response(question=user_message, chat_history=chat_history, key_start_indx=chat_idx)
              else: 
                if not self.realtime_service:
                 raise ValueError("Realtime service is not configured.")
                stream = self.realtime_service.stream_response(question=user_message, chat_history=chat_history, key_start_indx=chat_idx,formatted_results=formatted_results,payload = search_payload)

              for chunk in stream:
                 if isinstance(chunk, str):
                    yield chunk
                    continue 
                 if chunk_count == 0:
                    elapsed_ms = int((time.perf_counter() - t0) * 1000)
                    yield {"_activity" : {"event": "first_chunk", "route": query_type,"elapsed_ms": elapsed_ms}}
                 chunk_count += 1
                 if chunk_count % SAVE_EVERY_N_CHUNKS == 0:
                    self.save_chat_session(session_id, log_timing=False)
                 yield chunk
          except Exception as e:
              logger.error(f"Stream error: {e}", exc_info=True)
              yield {"_error": str(e)}
          finally:
             final_response = self.sessions[session_id][-1].content
             logger.info(f"[GENERAL-STEAM] Final response: {final_response}")
             self.save_chat_session(session_id)
              

    def save_chat_session(self, session_id: str, log_timing: bool = True):
        if session_id not in self.sessions or not self.sessions[session_id]:
            return
        message = self.sessions[session_id]
        safe_session_id = session_id.replace("-", "").replace(" ", "_")
        filename = f"chat_{safe_session_id}.json"
        filepath = CHATS_DATA_DIR / filename
        chat_dict = {
            "session_id": session_id,
            "messages": [{"role": msg.role, "content": msg.content} for msg in message]
        }
        max_retries = 3
        last_exc = None
        for attempt in range(max_retries):
            try:
                with self._save_lock:
                    t0 = time.perf_counter()
                    with open(filepath, "w", encoding="utf-8") as f:
                        json.dump(chat_dict, f, ensure_ascii=False, indent=2)
                    if log_timing:
                        logger.info(f"[TIMING] save_chat_session: {time.perf_counter() - t0:.3f}s")
                    return
            except OSError as e:
                last_exc = e
                if attempt < max_retries - 1:
                    time.sleep(0.1 * (attempt + 1))
            except Exception as e:
                logger.error(f"Failed to save chat session: {e}")
                return
        logger.error(f"Failed to save chat session after {max_retries} attempts: {last_exc}")

         