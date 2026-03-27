from typing import List, Optional, Iterator
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

import logging
import time


from config import( GROQ_API_KEYS, GROQ_MODEL, JARVIS_SYSTEM_PROMPT, GENERAL_CHAT_ADDENDUM)
from app.services.vector_store import VectorStoreService
from app.utils.time_info import get_time_information

logger = logging.getLogger("J.A.R.V.I.S")

GROQ_REQUEST_TIMEOUT = 60
ALL_APIS_FAILED_MESSAGE =(
    "I'm unable to process your request at the moment. Please try again later."
    "temporarily unavailable. Please try again later."
)
class ALLGroqAPIsFailedError(Exception):
    pass

def escape_curly_braces(text: str) -> str:
    if not text:
        return text
    return text.replace("{", "{{").replace("}", "}}")


def _is_rate_limit_error(exception: Exception) -> bool:
    
    msg = str(exception).lower()
    return "429" in msg or "rate limit" in msg or "too many requests" in msg

def _log_timing(label:str, elapsed: float, extra:str = ""):
    msg = f"{label} took {elapsed:.2f} seconds {extra}"
    if extra:
        msg += f" {extra}"
    logger.info(msg)

def _mask_api_key(key: str) -> str:
    if not key or len(key) <= 12:
        return "***masked***"
    return key[:4] + "****" + key[-4:]


class GroqService:
    def __init__(self, vector_store_service: VectorStoreService):
        if not GROQ_API_KEYS:
            raise ValueError("No GROQ API keys configured. Please set GROQ_API_KEY in .env")
        self.llms = [
            ChatGroq(
                model=GROQ_MODEL,
                api_key=key,
                temperature=0.5,
                max_tokens=2048,
            ) for key in GROQ_API_KEYS
        ]
        self.vector_store_service = vector_store_service
        logger.info(f"Initialized GroqService with {len(self.llms)} Groq clients")

    def _invoke_llm(self, prompt: ChatPromptTemplate, messages: List, question: str,key_start_indx: int = 0) -> str:
        n = len(self.llms)
        last_exception = None
        key_tried = []

        for j in range(n):
            i = (key_start_indx + j) % n
            key_tried.append(i)
            masked_key = _mask_api_key(GROQ_API_KEYS[i])
            logger.info(f"Trying API key {masked_key} (attempt {j + 1}/{n})")

            try:
                chain = prompt | self.llms[i]
                response = chain.invoke({"history": messages, "question": question})

                if j > 0:
                    logger.info(f"Successfully invoked Groq with API key {_mask_api_key(GROQ_API_KEYS[i])}")

                return response.content
            except Exception as e:
                last_exception = e
                if _is_rate_limit_error(e):
                    logger.warning(f"Rate limit reached for API key {_mask_api_key(GROQ_API_KEYS[i])}")
                else:
                    logger.warning(f"API key failed: {_mask_api_key(GROQ_API_KEYS[i])}")

        masked_all = ", ".join([_mask_api_key(GROQ_API_KEYS[i]) for i in key_tried])
        raise ALLGroqAPIsFailedError(f"Failed to invoke Groq with any of the API keys: {masked_all}") from last_exception
    

    def _stream_llm(
        self,
        prompt: ChatPromptTemplate,
        messages: List,
        question: str,
        key_start_indx: int = 0,
    ) -> Iterator[str]:
        n = len(self.llms)
        last_exception = None

        for j in range(n):
            i = (key_start_indx + j) % n
            masked_key = _mask_api_key(GROQ_API_KEYS[i])
            logger.info(f"Trying API key {masked_key} (attempt {j + 1}/{n})")

            try:
                chain = prompt | self.llms[i]
                chunk_count = 0
                first_chunk_time = None
                stream_start = time.perf_counter()

                for chunk in chain.stream({"history": messages, "question": question}):
                    if hasattr(chunk, "content"):
                        content = chunk.content or ""
                    elif isinstance(chunk, dict) and "content" in chunk:
                        content = chunk.get("content", "") or ""
                    else:
                        content = ""

                    if isinstance(content,str) and content:
                        if first_chunk_time is None:
                            first_chunk_time = time.perf_counter() - stream_start
                        chunk_count += 1
                        yield content
                total_stream = time.perf_counter() - stream_start
                _log_timing("groq_stream_total", total_stream, f"({chunk_count} chunks)")

                if j > 0 and chunk_count > 0:
                    logger.info(f"Successfully invoked Groq with API key {_mask_api_key(GROQ_API_KEYS[i])}")
                    logger.info(f"groq_stream_first_chunk took {first_chunk_time:.2f} seconds")

                return
            except Exception as e:
                last_exception = e
                if _is_rate_limit_error(e):
                    logger.warning(f"Rate limit reached for API key {_mask_api_key(GROQ_API_KEYS[i])}")
                else:
                    logger.warning(f"API key failed: {_mask_api_key(GROQ_API_KEYS[i])}")

        raise ALLGroqAPIsFailedError("Failed to stream with any API keys") from last_exception


    def _build_prompt_and_message(
        self,
        question: str,
        chat_history: Optional[List[tuple]] = None,
        extra_system_parts: Optional[List[str]] = None,
        mode_addendum: str = "",
    ) -> tuple:
        context = "" 
        contect_sources = []
        t0 = time.perf_counter()
        try:
            retriever = self.vector_store_service.get_retriever(k=10)
            context_docs = retriever.invoke(question)
            if context_docs:
                context = "\n".join([doc.page_content for doc in context_docs])
                contect_sources = [doc.metadata["source"] for doc in context_docs]
                logger.info(f"Found context from {len(context_docs)} sources in {time.perf_counter() - t0:.2f} seconds")
            else:
                logger.info(f"No context found in {time.perf_counter() - t0:.2f} seconds")
        except Exception as retrieval_err:
            logger.warning(f"Vector store retrieval failed: {retrieval_err}")
        finally:
            _log_timing("vector_store_retrieval", time.perf_counter() - t0)

        time_info = get_time_information()
        system_message = f"{JARVIS_SYSTEM_PROMPT}\n\nCurrent time and date: {time_info}\n"
        if context:
            escaped_context = escape_curly_braces(context)
            system_message += f"\n\nRelevant context from your learning data and past conversations:\n{escaped_context}"
        if extra_system_parts:
            system_message += "\n\n" + "\n".join(extra_system_parts)
        system_message += mode_addendum
        prompt = ChatPromptTemplate.from_messages([
            ("system",system_message),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{question}")
        ])

        messages = []
        if chat_history:
            for human_msg, ai_msg in chat_history:
                messages.append(HumanMessage(content=human_msg))
                messages.append(AIMessage(content=ai_msg))

        logger.info(f"Prompt built in {time.perf_counter() - t0:.2f} seconds")
        return prompt, messages

    def get_response(
            self,
            question: str = "",
            chat_history: Optional[List[tuple]] = None,
            key_start_indx: int = 0,
    )  -> str:
        try:
            prompt, messages = self._build_prompt_and_message(question, chat_history,mode_addendum=GENERAL_CHAT_ADDENDUM)
            t0 = time.perf_counter()
            result = self._invoke_llm(prompt, messages, question,key_start_indx=key_start_indx)
            _log_timing("groq_response", time.perf_counter() - t0)
            logger.info(f"Got response in {time.perf_counter() - t0:.2f} seconds")
            return result
        except ALLGroqAPIsFailedError:
            raise
        except Exception as e:
            logger.error(f"Failed to get response: {e}")
            raise Exception("Failed to get response") from e
        
    def stream_response(
            self,
            question: str = "",
            chat_history: Optional[List[tuple]] = None,
            key_start_indx: int = 0,) -> Iterator[str]:
            try:
                prompt, messages = self._build_prompt_and_message(question, chat_history,mode_addendum=GENERAL_CHAT_ADDENDUM)
                yield {"_activity":{"event": "content_retieved","message":"Retrieved relevant context from knowledge base"}}
                yield from self._stream_llm(prompt, messages, question,key_start_indx=key_start_indx)
            except ALLGroqAPIsFailedError:
                raise
            except Exception as e:
                logger.error(f"Failed to get response: {e}")
                raise Exception("Failed to get response") from e