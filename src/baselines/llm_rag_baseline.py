"""LLM with Retrieval-Augmented Generation (RAG) baseline."""

import sys
sys.path.append('..')

from typing import List, Dict
from utils.llm_chat import LLMChat
from prompts.templates import create_related_work_prompt, create_oracle_prompt


class LLM_RAG_Baseline:
    """LLM with retrieval-augmented generation for related work."""

    def __init__(self, retriever, llm_model: str = "deepseek-chat", corpus: Dict = None):
        self.retriever = retriever
        self.corpus = corpus
        self.llm = LLMChat(model_name=llm_model)

    def generate(self, paper: Dict, k: int = 50, include_intro: bool = True,
                 return_retrieved: bool = False, max_tokens: int = 2048):
        """Generate related work section for a paper."""
        query = paper['abstract']
        if include_intro:
            query += " " + paper['introduction']

        retrieved_ids = self.retriever.retrieve(query, k=k)

        retrieved_papers = []
        for doc_id, score in retrieved_ids:
            if doc_id in self.corpus:
                paper_info = self.corpus[doc_id].copy()
                paper_info['doc_id'] = doc_id
                retrieved_papers.append(paper_info)

        prompt = create_related_work_prompt(
            paper['title'],
            paper['abstract'],
            paper['introduction'] if include_intro else "",
            retrieved_papers,
            include_context=include_intro
        )

        generated = self.llm.chat(prompt, max_tokens=max_tokens, temperature=0.7)

        if return_retrieved:
            return generated, retrieved_papers
        return generated

    def generate_with_oracle(self, paper: Dict, gt_citations: List[int]) -> str:
        """Generate with oracle (perfect retrieval)."""
        gt_papers = [self.corpus[cid] for cid in gt_citations if cid in self.corpus]

        prompt = create_oracle_prompt(
            paper['title'],
            paper['abstract'],
            paper['introduction'],
            gt_papers
        )

        return self.llm.chat(prompt, max_tokens=1024, temperature=0.7)

    def batch_generate(self, papers: List[Dict], k: int = 20) -> List[str]:
        """Batch generation for multiple papers."""
        return [self.generate(paper, k=k) for paper in papers]
