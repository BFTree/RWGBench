"""
Prompt templates for related work generation using LLMs.

Provides various prompt engineering strategies:
- Standard prompts with retrieved papers
- Oracle prompts with ground truth citations
- Zero-shot prompts
- Few-shot prompts with examples
- Chain-of-thought prompts
"""

from .templates import (
    create_related_work_prompt,
    create_oracle_prompt,
    create_zero_shot_prompt,
    create_few_shot_prompt,
    create_chain_of_thought_prompt,
    create_extractive_summary
)

__all__ = [
    'create_related_work_prompt',
    'create_oracle_prompt',
    'create_zero_shot_prompt',
    'create_few_shot_prompt',
    'create_chain_of_thought_prompt',
    'create_extractive_summary'
]
