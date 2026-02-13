"""Direct generation baseline (no retrieval)."""

import sys
sys.path.append('..')

from typing import Dict, List, Tuple
from utils.llm_chat import LLMChat


class DirectBaseline:
    """Direct generation baseline without retrieval."""

    def __init__(self, llm_model: str = "deepseek-chat", corpus: Dict = None):
        self.corpus = corpus
        self.llm = LLMChat(model_name=llm_model)

    def generate(self, paper: Dict, k: int = 0, include_intro: bool = True,
                 return_retrieved: bool = False, max_tokens: int = 2048) -> Tuple[str, List]:
        """Generate related work section without retrieval."""
        prompt = self._create_direct_prompt(
            paper['title'],
            paper['abstract'],
            paper.get('introduction', '') if include_intro else ''
        )

        generated = self.llm.chat(prompt, max_tokens=max_tokens, temperature=0.7)

        if return_retrieved:
            return generated, []
        return generated

    def _create_direct_prompt(self, title: str, abstract: str, introduction: str) -> str:
        """Build prompt for direct generation without retrieved papers."""
        context = f"Abstract:\n{abstract}"
        if introduction:
            context += f"\n\nIntroduction:\n{introduction}"

        return f"""You are a research assistant helping to write a Related Work section for a scientific paper.

Based on your knowledge of the research field, write a comprehensive Related Work section for the following paper.

Paper Title: {title}

{context}

Instructions:
- Write a comprehensive Related Work section (4-8 paragraphs)
- Based on your knowledge, discuss relevant prior research in this field
- Identify the research context and background
- Highlight gaps or limitations in existing work that this paper addresses
- Position the current work in relation to prior research
- Use proper academic tone and clear organization
- Organize by research themes
- End by clearly positioning the current work and its contributions

Note: Since no specific papers are provided, discuss general research directions and key works in the field based on your knowledge. You may reference well-known papers and methods relevant to this research area.

Related Work Section:"""
