"""
Workflow-based baseline with iterative planning and retrieval.

Multi-step approach:
1. Plan: Identify research themes and required paper types
2. Retrieve: Search for papers based on plan
3. Refine: Evaluate retrieval quality and replan if needed
4. Generate: Create comprehensive related work

This mimics how researchers actually write related work sections.
"""

import sys
sys.path.append('..')

from typing import List, Dict, Tuple
from utils.llm_chat import LLMChat


class WorkflowBaseline:
    """Workflow-based related work generation with iterative refinement."""

    def __init__(self, retriever, llm_model: str = "gpt5", corpus: Dict = None):
        """
        Initialize workflow baseline.

        Args:
            retriever: Retriever instance (BM25 or Dense)
            llm_model: LLM to use for planning and generation
            corpus: Corpus dictionary
        """
        self.retriever = retriever
        self.corpus = corpus
        self.llm = LLMChat(model_name=llm_model)

    def plan_retrieval(self, paper: Dict) -> Dict:
        """
        Step 1: Plan what types of papers to retrieve.

        Analyzes the paper and identifies key research themes.

        Args:
            paper: Paper dict with title, abstract, introduction

        Returns:
            Dict with research_themes, keywords, and paper_types
        """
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

        # Parse JSON response
        try:
            import json
            # Extract JSON from response
            json_start = response.find('{')
            json_end = response.rfind('}') + 1
            if json_start != -1 and json_end > json_start:
                plan = json.loads(response[json_start:json_end])
            else:
                # Fallback to default plan
                plan = self._default_plan(paper)
        except:
            plan = self._default_plan(paper)

        return plan

    def _default_plan(self, paper: Dict) -> Dict:
        """Create default plan if parsing fails."""
        return {
            "research_themes": ["main topic"],
            "keywords": paper['title'].split()[:5],
            "paper_types": ["foundational", "recent"],
            "search_queries": [paper['abstract'][:500]]
        }

    def retrieve_with_plan(self, paper: Dict, plan: Dict, k_per_query: int = 20) -> List[Dict]:
        """
        Step 2: Retrieve papers based on plan.

        Uses multiple queries from the plan to retrieve diverse papers.

        Args:
            paper: Paper dict
            plan: Planning output
            k_per_query: Papers to retrieve per query

        Returns:
            List of retrieved papers with doc_id
        """
        all_retrieved = {}  # Use dict to deduplicate

        # Main query: abstract + introduction
        main_query = f"{paper['abstract']} {paper['introduction']}"
        retrieved_ids = self.retriever.retrieve(main_query, k=k_per_query)

        for doc_id, score in retrieved_ids:
            if doc_id in self.corpus:
                paper_info = self.corpus[doc_id].copy()
                paper_info['doc_id'] = doc_id
                paper_info['relevance_score'] = score
                paper_info['query_type'] = 'main'
                all_retrieved[doc_id] = paper_info

        # Additional queries from plan
        for i, query in enumerate(plan.get('search_queries', [])[:3]):  # Limit to 3 extra queries
            retrieved_ids = self.retriever.retrieve(query, k=k_per_query)

            for doc_id, score in retrieved_ids:
                if doc_id in self.corpus and doc_id not in all_retrieved:
                    paper_info = self.corpus[doc_id].copy()
                    paper_info['doc_id'] = doc_id
                    paper_info['relevance_score'] = score
                    paper_info['query_type'] = f'plan_query_{i}'
                    all_retrieved[doc_id] = paper_info

        # Convert to list and sort by relevance
        retrieved_papers = list(all_retrieved.values())
        retrieved_papers.sort(key=lambda x: x['relevance_score'], reverse=True)

        return retrieved_papers

    def evaluate_retrieval(self, paper: Dict, plan: Dict, retrieved_papers: List[Dict]) -> Dict:
        """
        Step 3: Evaluate retrieval quality and decide if refinement needed.

        Args:
            paper: Target paper
            plan: Current plan
            retrieved_papers: Retrieved papers

        Returns:
            Dict with evaluation results and refinement suggestions
        """
        # Sample some retrieved papers for evaluation
        sample_papers = retrieved_papers[:10]
        papers_text = "\n".join([
            f"- {p['title']}" for p in sample_papers
        ])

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

        # Parse evaluation
        try:
            import json
            json_start = response.find('{')
            json_end = response.rfind('}') + 1
            if json_start != -1 and json_end > json_start:
                evaluation = json.loads(response[json_start:json_end])
            else:
                evaluation = {"coverage_score": 7, "needs_refinement": False}
        except:
            evaluation = {"coverage_score": 7, "needs_refinement": False}

        return evaluation

    def refine_retrieval(self, paper: Dict, plan: Dict, evaluation: Dict,
                        current_retrieved: List[Dict], k: int = 20) -> List[Dict]:
        """
        Step 4: Refine retrieval based on evaluation.

        Args:
            paper: Target paper
            plan: Current plan
            evaluation: Evaluation results
            current_retrieved: Currently retrieved papers
            k: Additional papers to retrieve

        Returns:
            Enhanced list of retrieved papers
        """
        if not evaluation.get('needs_refinement', False):
            return current_retrieved

        # Retrieve additional papers for missing topics
        current_ids = {p['doc_id'] for p in current_retrieved}

        for query in evaluation.get('refinement_queries', [])[:2]:
            retrieved_ids = self.retriever.retrieve(query, k=k)

            for doc_id, score in retrieved_ids:
                if doc_id in self.corpus and doc_id not in current_ids:
                    paper_info = self.corpus[doc_id].copy()
                    paper_info['doc_id'] = doc_id
                    paper_info['relevance_score'] = score
                    paper_info['query_type'] = 'refinement'
                    current_retrieved.append(paper_info)
                    current_ids.add(doc_id)

        # Re-sort by relevance
        current_retrieved.sort(key=lambda x: x['relevance_score'], reverse=True)

        return current_retrieved

    def generate_related_work(self, paper: Dict, plan: Dict, retrieved_papers: List[Dict],
                             max_papers: int = 50, max_tokens: int = 2048) -> str:
        """
        Step 5: Generate comprehensive related work section.

        Args:
            paper: Target paper
            plan: Planning output
            retrieved_papers: Final retrieved papers
            max_papers: Maximum papers to include in prompt
            max_tokens: Maximum tokens to generate

        Returns:
            Generated related work text
        """
        # Build comprehensive prompt with planning context
        papers_text = ""
        for i, p in enumerate(retrieved_papers[:max_papers], 1):
            papers_text += f"\n[{i}] {p.get('title', 'Unknown')}\n"
            abstract = p.get('abstract', 'No abstract')
            papers_text += f"    {abstract[:500]}\n"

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

        generated = self.llm.chat(prompt, max_tokens=max_tokens, temperature=0.7)
        return generated

    def generate(self, paper: Dict, max_iterations: int = 2, k: int = 50,
                 return_retrieved: bool = False, max_tokens: int = 2048):
        """
        Full workflow: Plan → Retrieve → Evaluate → Refine → Generate

        Args:
            paper: Paper dict
            max_iterations: Maximum refinement iterations
            k: Papers to retrieve per query
            return_retrieved: If True, return (text, retrieved_papers)
            max_tokens: Maximum tokens to generate

        Returns:
            Generated related work text or (text, retrieved_papers)
        """
        print(f"  [Workflow] Step 1: Planning...")
        plan = self.plan_retrieval(paper)
        print(f"    Themes: {plan['research_themes'][:3]}")

        print(f"  [Workflow] Step 2: Initial retrieval...")
        retrieved_papers = self.retrieve_with_plan(paper, plan, k_per_query=k//2)
        print(f"    Retrieved {len(retrieved_papers)} papers")

        # Iterative refinement
        for iteration in range(max_iterations):
            print(f"  [Workflow] Step 3: Evaluating retrieval (iteration {iteration+1})...")
            evaluation = self.evaluate_retrieval(paper, plan, retrieved_papers)
            print(f"    Coverage: {evaluation.get('coverage_score', 0)}/10")

            if not evaluation.get('needs_refinement', False):
                print(f"    Retrieval quality sufficient")
                break

            print(f"  [Workflow] Step 4: Refining retrieval...")
            retrieved_papers = self.refine_retrieval(
                paper, plan, evaluation, retrieved_papers, k=k//4
            )
            print(f"    Now have {len(retrieved_papers)} papers")

        print(f"  [Workflow] Step 5: Generating related work...")
        generated = self.generate_related_work(
            paper, plan, retrieved_papers,
            max_papers=min(len(retrieved_papers), 50),
            max_tokens=max_tokens
        )

        if return_retrieved:
            return generated, retrieved_papers[:50]  # Return top 50 for consistency
        return generated


def main():
    """Example usage of workflow baseline."""
    print("Workflow Baseline Example\n")
    print("This baseline uses iterative planning and retrieval:")
    print("1. Plan: Identify research themes")
    print("2. Retrieve: Multi-query retrieval")
    print("3. Evaluate: Check coverage")
    print("4. Refine: Add missing papers")
    print("5. Generate: Write comprehensive related work")


if __name__ == "__main__":
    main()
