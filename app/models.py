from pydantic import BaseModel, Field
from typing import List, Optional

class chatMessage(BaseModel):
  role: str
  content: str

class ChatRequest(BaseModel):
  message: str = Field(...,min_length=1, max_length=32_000)
  session_id: Optional[str] = None
  tts: bool = False

class ChatResponse(BaseModel):
  session_id: str
  response: str

class ChatHistory(BaseModel):
  session_id: str
  messages: List[chatMessage]

class TTSRequest(BaseModel):
  text: str = Field(..., min_length=1, max_length=5000)
