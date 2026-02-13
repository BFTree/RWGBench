"""
LLM-as-Judge for language quality evaluation.

Evaluates:
- Coherence (连贯性): Logical flow and organization
- Fluency (流畅性): Natural and grammatical language
- Academic Style (学术风格): Appropriate academic tone

References:
- LLM-as-Judge: Zheng et al. "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (NeurIPS 2023)
"""

import sys
sys.path.append('..')

import re
from typing import Dict


class LLMJudge:
    """LLM-based evaluation for language quality."""

    def __init__(self, llm_chat=None, model_name: str = "deepseek"):
        """
        Initialize LLM Judge.

        Args:
            llm_chat: Existing LLMChat instance (optional)
            model_name: Model to use if creating new instance
        """
        self.llm_chat = llm_chat
        self.model_name = model_name

    def _get_llm(self):
        """Lazy load LLM."""
        if self.llm_chat is None:
            from utils.llm_chat import LLMChat
            self.llm_chat = LLMChat(model_name=self.model_name)
        return self.llm_chat

    def evaluate(self, generated_text: str) -> Dict[str, float]:
        """
        Evaluate language quality of generated related work.

        Args:
            generated_text: Generated related work text

        Returns:
            Dictionary with language quality scores (0-1 scale)
        """
        llm = self._get_llm()

        prompt = f"""You are evaluating the language quality of a Generated Related Work section.

Generated Text:
{generated_text[:2500]}

Evaluate the text on these three dimensions. For each, provide a score from 1-5:

1. **Coherence** (连贯性): Is the text logically organized with smooth transitions?
   - 5: Excellent logical flow, clear paragraph structure, smooth transitions
   - 4: Good organization, minor transition issues
   - 3: Acceptable, some abrupt jumps between topics
   - 2: Poor organization, hard to follow
   - 1: Incoherent, no logical structure

2. **Fluency** (流畅性): Is the language natural and grammatically correct?
   - 5: Native-level fluency, no grammatical errors
   - 4: Very fluent, minor issues
   - 3: Acceptable fluency, some awkward phrases
   - 2: Noticeable errors affecting readability
   - 1: Many errors, difficult to read

3. **Academic Style** (学术风格): Is the tone appropriate for academic writing?
   - 5: Excellent academic tone, precise terminology
   - 4: Good academic style, minor informalities
   - 3: Acceptable, occasionally too casual or verbose
   - 2: Inconsistent style, inappropriate tone
   - 1: Not academic, inappropriate for scholarly work

Output your scores in exactly this format:
Coherence: [1-5]
Fluency: [1-5]
Academic: [1-5]

Scores:"""

        try:
            response = llm.chat(prompt, max_tokens=128, temperature=0.0)
            scores = self._parse_scores(response)
            return scores
        except Exception as e:
            print(f"Warning: LLM Judge evaluation failed: {e}")
            return {
                'llm_coherence': 0.5,
                'llm_fluency': 0.5,
                'llm_academic': 0.5,
                'llm_overall': 0.5,
                'llm_judge_error': str(e)
            }

    def _parse_scores(self, response: str) -> Dict[str, float]:
        """Parse scores from LLM response."""
        scores = {}
        response_lower = response.lower()

        # Parse each dimension
        for dim, key in [('coherence', 'llm_coherence'),
                         ('fluency', 'llm_fluency'),
                         ('academic', 'llm_academic')]:
            pattern = rf'{dim}[:\s]*(\d)'
            match = re.search(pattern, response_lower)
            if match:
                raw_score = int(match.group(1))
                raw_score = max(1, min(5, raw_score))  # Clamp to 1-5
                scores[key] = (raw_score - 1) / 4.0  # Normalize to 0-1
            else:
                scores[key] = 0.5

        # Compute overall score (average of all dimensions)
        scores['llm_overall'] = (scores['llm_coherence'] + scores['llm_fluency'] + scores['llm_academic']) / 3.0

        return scores


def main():
    """Example usage."""
    print("LLM Judge - Language Quality Evaluation")
    print("=" * 50)
    print("""
Usage:
    from metrics.llm_judge import LLMJudge

    judge = LLMJudge(model_name='deepseek')
    scores = judge.evaluate(generated_text)

    # Returns:
    # {
    #     'llm_coherence': 0.75,   # 连贯性
    #     'llm_fluency': 0.80,     # 流畅性
    #     'llm_academic': 0.85,    # 学术风格
    #     'llm_overall': 0.80      # 整体分数 (平均)
    # }
    """)


if __name__ == "__main__":
    main()
