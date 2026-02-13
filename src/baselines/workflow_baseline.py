"""Workflow-based baseline: Plan → Retrieve → Evaluate → Refine → Generate."""

import sys
sys.path.append('..')

import json
from typing import List, Dict
from utils.llm_chat import LLMChat


class WorkflowBaseline:
    """Workflow-based related work generation with iterative refinement."""

    def __init__(self, retriever, llm_model: str = "deepseek-chat", corpus: Dict = None):
        self.retriever = retriever
        self.corpus = corpus
        self.llm = LLMChat(model_name=llm_model)

    def plan_retrieval(self, paper: Dict) -> Dict:
        """Analyze paper and identify research themes and search queries."""
        prompt = f"""You are a research assistant planning to write a Related Work section.

Analyze the following paper and identify what types of related papers should be cited:

Title: {paper['title']}

Abstract: {paper['abstract']}

Introduction: {paper['introduction'][:1000]}

Your task:
1. Identify 3-5 main research themes relevant to this paper
2. List key technical terms and methods
3. Specify types of papers needed (e.g., foundational work, recent advances, similar methods, comparison baselines)

Output your analysis in this JSON format:
{{
  "research_themes": ["theme1", "theme2", "theme3"],
  "keywords": ["keyword1", "keyword2", ...],
  "paper_types": ["foundational", "recent_advances", "similar_methods", "baselines"],
  "search_queries": ["query1 for foundational work", "query2 for recent advances", ...]
}}

JSON:"""

        response = self.llm.chat(prompt, max_tokens=1024, temperature=0.3)

        try:
            json_start = response.find('{')
            json_end = response.rfind('}') + 1
            if json_start != -1 and json_end > json_start:
                return json.loads(response[json_start:json_end])
        except:
            pass
        return self._default_plan(paper)

    def _default_plan(self, paper: Dict) -> Dict:
        return {
            "research_themes": ["main topic"],
            "keywords": paper['title'].split()[:5],
            "paper_types": ["foundational", "recent"],
            "search_queries": [paper['abstract'][:500]]
        }

    def retrieve_with_plan(self, paper: Dict, plan: Dict, k_per_query: int = 20) -> List[Dict]:
        """Retrieve papers using multiple queries from the plan."""
        all_retrieved = {}

        main_query = f"{paper['abstract']} {paper['introduction']}"
        for doc_id, score in self.retriever.retrieve(main_query, k=k_per_query):
            if doc_id in self.corpus:
                p = self.corpus[doc_id].copy()
                p['doc_id'] = doc_id
                p['relevance_score'] = score
                p['query_type'] = 'main'
                all_retrieved[doc_id] = p

        for i, query in enumerate(plan.get('search_queries', [])[:3]):
            for doc_id, score in self.retriever.retrieve(query, k=k_per_query):
                if doc_id in self.corpus and doc_id not in all_retrieved:
                    p = self.corpus[doc_id].copy()
                    p['doc_id'] = doc_id
                    p['relevance_score'] = score
                    p['query_type'] = f'plan_query_{i}'
                    all_retrieved[doc_id] = p

        retrieved = list(all_retrieved.values())
        retrieved.sort(key=lambda x: x['relevance_score'], reverse=True)
        return retrieved

    def evaluate_retrieval(self, paper: Dict, plan: Dict, retrieved_papers: List[Dict]) -> Dict:
        """Evaluate retrieval coverage and decide if refinement is needed."""
        papers_text = "\n".join([f"- {p['title']}" for p in retrieved_papers[:10]])

        prompt = f"""You are evaluating the quality of retrieved papers for a related work section.

Target Paper: {paper['title']}
Research Themes: {', '.join(plan['research_themes'])}

Retrieved Papers (top 10):
{papers_text}

Evaluate:
1. Coverage: Do these papers cover all research themes?
2. Diversity: Are there papers from different perspectives?
3. Gaps: What types of papers are missing?

Output JSON:
{{
  "coverage_score": 0-10,
  "needs_refinement": true/false,
  "missing_topics": ["topic1", "topic2"],
  "refinement_queries": ["new query1", "new query2"]
}}

JSON:"""

        response = self.llm.chat(prompt, max_tokens=512, temperature=0.3)

        try:
            json_start = response.find('{')
            json_end = response.rfind('}') + 1
            if json_start != -1 and json_end > json_start:
                return json.loads(response[json_start:json_end])
        except:
            pass
        return {"coverage_score": 7, "needs_refinement": False}

    def refine_retrieval(self, paper: Dict, plan: Dict, evaluation: Dict,
                         current_retrieved: List[Dict], k: int = 20) -> List[Dict]:
        """Retrieve additional papers for missing topics."""
        if not evaluation.get('needs_refinement', False):
            return current_retrieved

        current_ids = {p['doc_id'] for p in current_retrieved}
        for query in evaluation.get('refinement_queries', [])[:2]:
            for doc_id, score in self.retriever.retrieve(query, k=k):
                if doc_id in self.corpus and doc_id not in current_ids:
                    p = self.corpus[doc_id].copy()
                    p['doc_id'] = doc_id
                    p['relevance_score'] = score
                    p['query_type'] = 'refinement'
                    current_retrieved.append(p)
                    current_ids.add(doc_id)

        current_retrieved.sort(key=lambda x: x['relevance_score'], reverse=True)
        return current_retrieved

    def generate_related_work(self, paper: Dict, plan: Dict, retrieved_papers: List[Dict],
                              max_papers: int = 50, max_tokens: int = 2048) -> str:
        """Generate related work section from plan and retrieved papers."""
        papers_text = ""
        for i, p in enumerate(retrieved_papers[:max_papers], 1):
            papers_text += f"\n[{i}] {p.get('title', 'Unknown')}\n"
            papers_text += f"    {p.get('abstract', 'No abstract')[:500]}\n"

        themes_text = ", ".join(plan['research_themes'])

        prompt = f"""You are a research assistant writing a comprehensive Related Work section.

Target Paper: {paper['title']}

Abstract: {paper['abstract']}

Introduction: {paper['introduction'][:1000]}

Research Themes Identified: {themes_text}

Retrieved Papers:
{papers_text}

Instructions:
Write a comprehensive Related Work section (5-8 paragraphs) that:
1. Organizes papers by research themes: {themes_text}
2. Cites 15-25 relevant papers using [citation numbers]
3. Discusses foundational work, recent advances, and similar methods
4. Highlights gaps in existing work
5. Positions the current paper's contributions

Use academic tone and proper transitions between themes.

Related Work Section:"""

        return self.llm.chat(prompt, max_tokens=max_tokens, temperature=0.7)

    def generate(self, paper: Dict, max_iterations: int = 2, k: int = 50,
                 return_retrieved: bool = False, max_tokens: int = 2048):
        """Full workflow: Plan → Retrieve → Evaluate → Refine → Generate."""
        plan = self.plan_retrieval(paper)
        retrieved_papers = self.retrieve_with_plan(paper, plan, k_per_query=k // 2)

        for _ in range(max_iterations):
            evaluation = self.evaluate_retrieval(paper, plan, retrieved_papers)
            if not evaluation.get('needs_refinement', False):
                break
            retrieved_papers = self.refine_retrieval(paper, plan, evaluation, retrieved_papers, k=k // 4)

        generated = self.generate_related_work(
            paper, plan, retrieved_papers,
            max_papers=min(len(retrieved_papers), 50),
            max_tokens=max_tokens
        )

        if return_retrieved:
            return generated, retrieved_papers[:50]
        return generated
