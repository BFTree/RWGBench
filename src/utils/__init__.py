"""
Utility modules for related work generation benchmark.

Provides:
- LLMChat: Unified interface for LLM inference (DeepSeek, Llama, Qwen)
"""

from .llm_chat import LLMChat, create_chat_model

__all__ = ['LLMChat', 'create_chat_model']
