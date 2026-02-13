"""
Prompt templates for related work generation using LLMs.
"""

def create_related_work_prompt(paper_title: str, paper_abstract: str,
                               introduction: str, retrieved_papers: list,
                               include_context: bool = True) -> str:
    """
    Create prompt for related work generation.

    Args:
        paper_title: Title of the target paper
        paper_abstract: Abstract of the target paper
        introduction: Introduction section of the target paper
        retrieved_papers: List of dicts with 'title' and 'abstract' of cited papers
        include_context: Whether to include full introduction or just abstract

    Returns:
        Formatted prompt string
    """
    # Build context
    if include_context:
        context = f"Abstract:\n{paper_abstract}\n\nIntroduction:\n{introduction}"
    else:
        context = f"Abstract:\n{paper_abstract}"

    # Build retrieved papers section
    # Show more papers and more abstract content for better context
    papers_text = ""
    max_papers = min(len(retrieved_papers), 50)  # Up to 50 papers for comprehensive coverage

    for i, paper in enumerate(retrieved_papers[:max_papers], 1):
        papers_text += f"\n[{i}] {paper.get('title', 'Unknown')}\n"
        # Show more abstract (up to 500 chars for better context)
        abstract = paper.get('abstract', 'No abstract')
        abstract_preview = abstract[:500] if len(abstract) > 500 else abstract
        papers_text += f"    {abstract_preview}\n"

    prompt = f"""You are a research assistant helping to write a Related Work section for a scientific paper.

Given the paper's abstract and introduction below, along with relevant related papers, write a comprehensive Related Work section that:
1. Summarizes relevant prior research (cite multiple related papers)
2. Identifies the research context and background
3. Highlights gaps or limitations in existing work
4. Positions the current work in relation to prior research

Paper Title: {paper_title}

{context}

Relevant Papers:
{papers_text}

Instructions:
- Write a comprehensive Related Work section (4-8 paragraphs)
- Cite at least 10-20 relevant papers from the list above using [citation numbers]
- Use proper academic tone and clear organization
- Reference papers using [citation numbers] format (e.g., [1], [2], [5][6])
- Group related papers together when discussing similar topics
- Organize by research themes or chronologically
- End by clearly positioning the current work and its contributions

Related Work Section:"""

    return prompt


def create_oracle_prompt(paper_title: str, paper_abstract: str,
                        introduction: str, gt_cited_papers: list) -> str:
    """
    Create prompt for oracle experiment (with ground truth citations).

    Args:
        paper_title: Title of the target paper
        paper_abstract: Abstract of the target paper
        introduction: Introduction section
        gt_cited_papers: Ground truth cited papers (perfect retrieval)

    Returns:
        Formatted prompt string
    """
    return create_related_work_prompt(
        paper_title, paper_abstract, introduction,
        gt_cited_papers, include_context=True
    )


def create_zero_shot_prompt(paper_title: str, paper_abstract: str) -> str:
    """
    Create zero-shot prompt (no retrieved papers).

    Args:
        paper_title: Title of the target paper
        paper_abstract: Abstract of the target paper

    Returns:
        Formatted prompt string
    """
    prompt = f"""Write a Related Work section for the following research paper.

Title: {paper_title}

Abstract: {paper_abstract}

Based on your knowledge of related research in this area, write a comprehensive Related Work section that covers:
1. Background and prior approaches
2. Key related papers and their contributions
3. Gaps or limitations in existing work
4. How this work relates to the literature

Related Work Section:"""

    return prompt


def create_few_shot_prompt(paper_title: str, paper_abstract: str,
                          introduction: str, retrieved_papers: list,
                          examples: list) -> str:
    """
    Create few-shot prompt with examples.

    Args:
        paper_title: Title of the target paper
        paper_abstract: Abstract of the target paper
        introduction: Introduction section
        retrieved_papers: List of retrieved related papers
        examples: List of (abstract, related_work) example pairs

    Returns:
        Formatted prompt string
    """
    # Add examples
    examples_text = ""
    for i, (ex_abstract, ex_related_work) in enumerate(examples, 1):
        examples_text += f"\nExample {i}:\n"
        examples_text += f"Abstract: {ex_abstract[:300]}...\n\n"
        examples_text += f"Related Work: {ex_related_work[:400]}...\n"
        examples_text += "-" * 80 + "\n"

    # Build main prompt
    papers_text = ""
    for i, paper in enumerate(retrieved_papers[:20], 1):
        papers_text += f"\n[{i}] {paper.get('title', 'Unknown')}\n"
        papers_text += f"    {paper.get('abstract', 'No abstract')[:200]}...\n"

    prompt = f"""You are a research assistant writing Related Work sections for scientific papers.

Here are some examples of well-written Related Work sections:
{examples_text}

Now write a Related Work section for this new paper:

Title: {paper_title}

Abstract: {paper_abstract}

Introduction: {introduction}

Relevant Papers:
{papers_text}

Related Work Section:"""

    return prompt


def create_chain_of_thought_prompt(paper_title: str, paper_abstract: str,
                                  introduction: str, retrieved_papers: list) -> str:
    """
    Create chain-of-thought prompt (step-by-step reasoning).

    Args:
        paper_title: Title of the target paper
        paper_abstract: Abstract of the target paper
        introduction: Introduction section
        retrieved_papers: List of retrieved related papers

    Returns:
        Formatted prompt string
    """
    papers_text = ""
    for i, paper in enumerate(retrieved_papers[:20], 1):
        papers_text += f"\n[{i}] {paper.get('title', 'Unknown')}\n"
        papers_text += f"    {paper.get('abstract', 'No abstract')[:200]}...\n"

    prompt = f"""Write a Related Work section for this paper by following these steps:

Title: {paper_title}
Abstract: {paper_abstract}
Introduction: {introduction}

Relevant Papers:
{papers_text}

Step 1: Identify the main research themes/topics in the relevant papers.
Themes:

Step 2: For each theme, identify the key papers and their contributions.
Theme Analysis:

Step 3: Identify gaps or limitations in existing work.
Gaps:

Step 4: Now write the complete Related Work section, organizing by themes and ending with how this work addresses the gaps.
Related Work Section:"""

    return prompt


# Template for extractive summarization (used in SciBERT baseline)
def create_extractive_summary(retrieved_papers: list, max_sentences: int = 10) -> str:
    """
    Create extractive summary from retrieved papers.

    Args:
        retrieved_papers: List of paper dicts
        max_sentences: Maximum sentences to extract

    Returns:
        Extractive summary text
    """
    summary_parts = []

    for i, paper in enumerate(retrieved_papers[:max_sentences], 1):
        title = paper.get('title', 'Unknown')
        abstract = paper.get('abstract', 'No abstract')

        # Extract first sentence of abstract
        first_sentence = abstract.split('.')[0] + '.'

        summary_parts.append(f"{title} {first_sentence}")

    return " ".join(summary_parts)


def main():
    """Example usage of prompt templates."""
    # Example data
    title = "BERT: Pre-training of Deep Bidirectional Transformers"
    abstract = "We introduce BERT, a new language representation model..."
    intro = "Natural language processing has seen significant progress..."

    retrieved = [
        {'title': 'Attention Is All You Need', 'abstract': 'We propose the Transformer...'},
        {'title': 'GPT: Generative Pre-Training', 'abstract': 'We demonstrate that...'}
    ]

    # Generate prompt
    prompt = create_related_work_prompt(title, abstract, intro, retrieved)

    print("Generated Prompt:")
    print(prompt[:500] + "...\n")

    print("Other available templates:")
    print("- create_oracle_prompt (for oracle experiment)")
    print("- create_zero_shot_prompt (no retrieval)")
    print("- create_few_shot_prompt (with examples)")
    print("- create_chain_of_thought_prompt (step-by-step)")


if __name__ == "__main__":
    main()
