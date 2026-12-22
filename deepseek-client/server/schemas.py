"""Pydantic request schemas for the OpenAI-compatible chat completions API."""

from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel

from .config import DEFAULT_MODEL


class FunctionDefinition(BaseModel):
    name: str
    description: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None


class Tool(BaseModel):
    type: str = "function"
    function: FunctionDefinition


class ToolChoice(BaseModel):
    type: Optional[str] = None
    function: Optional[Dict[str, str]] = None


class ChatMessage(BaseModel):
    role: str
    # Plain string OR list of content parts (text/file/document/image_url).
    content: Union[str, List[dict], None] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model: str = DEFAULT_MODEL
    messages: List[ChatMessage]
    stream: bool = False
    # Extra field; clients may echo it back to resume a prior chat.
    conversation_id: Optional[str] = None
    # DeepThink toggle via extra_body.
    thinking: bool = False
    # Web search toggle via extra_body.
    search: bool = False
    tools: Optional[List[Tool]] = None
    tool_choice: Optional[Union[str, ToolChoice]] = "auto"
    # Accepted for OpenAI compatibility; not forwarded to DeepSeek.
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    user: Optional[str] = None
