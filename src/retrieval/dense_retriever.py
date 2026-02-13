"""
Dense retrieval using BGE/GritLM embeddings and FAISS.

References:
- BGE: Xiao et al. "C-Pack: Packaged Resources To Advance General Chinese Embedding" (2023)
- GritLM: Muennighoff et al. "Generative Representational Instruction Tuning" (2024)
- Dense retrieval: Karpukhin et al. "Dense Passage Retrieval for Open-Domain Question Answering" (EMNLP 2020)
- FAISS: Johnson et al. "Billion-scale similarity search with GPUs" (IEEE Trans 2019)
"""

import numpy as np
import torch
from typing import List, Dict, Tuple
from pathlib import Path
import pickle
from tqdm import tqdm


class DenseRetriever:
    """Dense retrieval using embedding models and FAISS."""

    def __init__(self, model_name: str = "BAAI/bge-large-en-v1.5", device: str = None):
        """
        Initialize dense retriever.

        Args:
            model_name: HuggingFace model name for encoding
                - "BAAI/bge-large-en-v1.5" (recommended, 1024-dim)
                - "BAAI/bge-base-en-v1.5" (smaller, 768-dim)
                - "GritLM/GritLM-7B" (requires transformers<=4.36)
            device: Device to use ('cuda' or 'cpu')
        """
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'

        self.device = device
        self.model_name = model_name
        self.is_gritlm = "gritlm" in model_name.lower()
        self.is_bge = "bge" in model_name.lower()

        print(f"Loading encoder: {model_name}")

        if self.is_gritlm:
            self._load_gritlm(model_name)
        elif self.is_bge:
            self._load_bge(model_name)
        else:
            self._load_standard_model(model_name)

        self.index = None
        self.doc_ids = []
        self.embeddings = None

    def _load_gritlm(self, model_name: str):
        """Load GritLM model using the gritlm library (required)."""
        try:
            from gritlm import GritLM
        except ImportError:
            raise ImportError(
                "gritlm library is required for GritLM models. "
                "Install with: pip install gritlm"
            )

        try:
            # Load GritLM in embedding mode only (saves memory)
            self.model = GritLM(model_name, torch_dtype="auto", mode="embedding")
            self.tokenizer = None  # GritLM handles tokenization internally
            print(f"✓ GritLM loaded successfully (embedding mode)")
        except Exception as e:
            raise RuntimeError(
                f"Failed to load GritLM model: {e}\n"
                "Make sure you have the gritlm library installed: pip install gritlm\n"
                "And sufficient GPU memory for the model."
            )

    @staticmethod
    def _gritlm_instruction(instruction: str) -> str:
        """Wrap instruction in GritLM format."""
        return "<|user|>\n" + instruction + "\n<|embed|>\n" if instruction else "<|embed|>\n"

    def _load_bge(self, model_name: str):
        """Load BGE model using transformers."""
        from transformers import AutoTokenizer, AutoModel

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        print(f"✓ BGE model loaded successfully")

    def _load_standard_model(self, model_name: str):
        """Load standard encoder model (e.g., SciBERT)."""
        from transformers import AutoTokenizer, AutoModel

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    def encode_texts(self, texts: List[str], batch_size: int = 4,
                     max_length: int = 512, is_query: bool = False) -> np.ndarray:
        """
        Encode texts to dense vectors.

        Args:
            texts: List of text strings
            batch_size: Batch size for encoding
            max_length: Maximum sequence length
            is_query: Whether texts are queries (for instruction-based models)

        Returns:
            Numpy array of embeddings (n_texts, embedding_dim)
        """
        if self.is_gritlm:
            return self._encode_gritlm(texts, batch_size, max_length, is_query)
        elif self.is_bge:
            return self._encode_bge(texts, batch_size, is_query)
        else:
            return self._encode_standard(texts, batch_size, max_length)

    def _encode_bge(self, texts: List[str], batch_size: int, is_query: bool) -> np.ndarray:
        """Encode using BGE model via transformers."""
        # BGE uses query instruction prefix for queries
        if is_query:
            instruction = "Represent this sentence for searching relevant passages: "
            texts = [instruction + t for t in texts]

        embeddings = []

        with torch.no_grad():
            for i in tqdm(range(0, len(texts), batch_size), desc="Encoding"):
                batch_texts = texts[i:i + batch_size]

                # Tokenize
                inputs = self.tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    max_length=512,
                    truncation=True,
                    padding=True
                ).to(self.device)

                # Encode
                outputs = self.model(**inputs)

                # BGE uses CLS token embedding
                batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                embeddings.append(batch_embeddings)

        return np.vstack(embeddings)

    def _encode_gritlm(self, texts: List[str], batch_size: int,
                       max_length: int, is_query: bool) -> np.ndarray:
        """Encode using GritLM with instructions."""
        # GritLM uses different instructions for queries vs documents
        if is_query:
            instruction = self._gritlm_instruction(
                "Given a scientific paper query, retrieve relevant papers that should be cited."
            )
        else:
            instruction = self._gritlm_instruction("")  # No instruction for documents

        embeddings = []

        for i in tqdm(range(0, len(texts), batch_size), desc="Encoding"):
            batch_texts = texts[i:i + batch_size]

            # GritLM encode method
            batch_embeddings = self.model.encode(
                batch_texts,
                instruction=instruction,
                max_length=max_length
            )

            if isinstance(batch_embeddings, torch.Tensor):
                batch_embeddings = batch_embeddings.cpu().numpy()

            embeddings.append(batch_embeddings)

        return np.vstack(embeddings)

    def _encode_standard(self, texts: List[str], batch_size: int,
                         max_length: int) -> np.ndarray:
        """Encode using standard transformer model."""
        embeddings = []

        with torch.no_grad():
            for i in tqdm(range(0, len(texts), batch_size), desc="Encoding"):
                batch_texts = texts[i:i + batch_size]

                # Tokenize
                inputs = self.tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    max_length=max_length,
                    truncation=True,
                    padding=True
                ).to(self.device)

                # Encode
                outputs = self.model(**inputs)

                # Use [CLS] token embedding or mean pooling
                if hasattr(outputs, 'last_hidden_state'):
                    # Mean pooling
                    attention_mask = inputs['attention_mask']
                    token_embeddings = outputs.last_hidden_state
                    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
                    batch_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
                    batch_embeddings = batch_embeddings.cpu().numpy()
                else:
                    batch_embeddings = outputs[0][:, 0, :].cpu().numpy()

                embeddings.append(batch_embeddings)

        return np.vstack(embeddings)

    def build_index(self, corpus: Dict[int, Dict], save_path: str = None,
                    batch_size: int = 4):
        """
        Build FAISS index from corpus.

        Args:
            corpus: Dictionary mapping doc_id to document dict
            save_path: Path to save embeddings (optional)
            batch_size: Batch size for encoding
        """
        print(f"Building dense index for {len(corpus)} documents...")
        print(f"Using model: {self.model_name}")

        # Extract documents
        self.doc_ids = list(corpus.keys())
        texts = []

        for doc_id in self.doc_ids:
            doc = corpus[doc_id]
            text = f"{doc.get('title', '')} {doc.get('abstract', '')}"
            texts.append(text)

        # Encode documents (not queries)
        self.embeddings = self.encode_texts(texts, batch_size=batch_size, is_query=False)

        print(f"Embeddings shape: {self.embeddings.shape}")

        # Build FAISS index
        self._build_faiss_index()

        # Save if requested
        if save_path:
            self.save_index(save_path)

        print("Index built successfully")

    def _build_faiss_index(self, use_gpu: bool = False):
        """
        Build FAISS index from embeddings.

        Uses IVF (Inverted File) index for fast retrieval on large corpora.
        For <100k documents: uses flat index (exact search)
        For >100k documents: uses IVF index (approximate search, much faster)
        """
        try:
            import faiss
        except ImportError:
            print("ERROR: FAISS not installed. Install with: pip install faiss-cpu")
            print("Or for GPU version: pip install faiss-gpu")
            return

        # Ensure float32 for FAISS
        self.embeddings = self.embeddings.astype(np.float32)

        dimension = self.embeddings.shape[1]
        n_docs = self.embeddings.shape[0]

        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(self.embeddings)

        # Choose index type based on corpus size
        if n_docs < 100000:
            # Small corpus: use exact search (fast enough)
            print(f"Using exact search (IndexFlatIP) for {n_docs} documents")
            self.index = faiss.IndexFlatIP(dimension)
        else:
            # Large corpus: use IVF for faster approximate search
            # Number of clusters (nlist): sqrt(N) is a good heuristic
            nlist = int(np.sqrt(n_docs))
            nlist = max(100, min(nlist, 4096))  # Clamp between 100 and 4096

            print(f"Using IVF index with {nlist} clusters for {n_docs} documents")
            print("(This provides ~10-50x speedup with minimal accuracy loss)")

            # Create IVF index
            quantizer = faiss.IndexFlatIP(dimension)
            self.index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT)

            # Train the index (clustering)
            print("Training IVF index...")
            self.index.train(self.embeddings)

            # Set search parameters
            # nprobe: number of clusters to search (higher = more accurate but slower)
            # nprobe = sqrt(nlist) is a good balance
            self.index.nprobe = max(10, int(np.sqrt(nlist)))
            print(f"Search will use nprobe={self.index.nprobe} clusters")

        # Add vectors to index
        self.index.add(self.embeddings)

        print(f"✓ FAISS index built: {self.index.ntotal} vectors")

    def save_index(self, save_path: str):
        """
        Save embeddings and doc IDs to disk.

        Args:
            save_path: Path to save index (without extension)
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # Save embeddings
        np.save(f"{save_path}_embeddings.npy", self.embeddings)

        # Save doc IDs
        with open(f"{save_path}_doc_ids.pkl", 'wb') as f:
            pickle.dump(self.doc_ids, f)

        # Save model name for reference
        with open(f"{save_path}_config.pkl", 'wb') as f:
            pickle.dump({'model_name': self.model_name}, f)

        print(f"Index saved to {save_path}_*")

    def load_index(self, load_path: str):
        """
        Load pre-computed embeddings and doc IDs.

        Args:
            load_path: Path to load index from (without extension)
        """
        load_path = Path(load_path)

        # Load embeddings
        embeddings_path = f"{load_path}_embeddings.npy"
        if not Path(embeddings_path).exists():
            print(f"ERROR: Embeddings not found at {embeddings_path}")
            return

        print(f"Loading embeddings from {embeddings_path}...")
        self.embeddings = np.load(embeddings_path)

        # Load doc IDs
        doc_ids_path = f"{load_path}_doc_ids.pkl"
        with open(doc_ids_path, 'rb') as f:
            self.doc_ids = pickle.load(f)

        print(f"Loaded {len(self.doc_ids)} document embeddings")

        # Rebuild FAISS index (IVF if large corpus)
        print("Building FAISS index...")
        self._build_faiss_index()

        print(f"✓ Index loaded from {load_path}")

    def retrieve(self, query: str, k: int = 20) -> List[Tuple[int, float]]:
        """
        Retrieve top-k documents for query.

        Args:
            query: Query string
            k: Number of documents to retrieve

        Returns:
            List of (doc_id, score) tuples, sorted by score descending
        """
        if self.index is None:
            print("ERROR: Index not built. Call build_index() or load_index() first.")
            return []

        # Encode query (with is_query=True for instruction-based models)
        query_embedding = self.encode_texts([query], batch_size=1, is_query=True)
        query_embedding = query_embedding.astype(np.float32)

        # Normalize for cosine similarity
        try:
            import faiss
            faiss.normalize_L2(query_embedding)
        except ImportError:
            print("ERROR: FAISS not installed")
            return []

        # Search
        scores, indices = self.index.search(query_embedding, k)

        # Convert to (doc_id, score) tuples
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < len(self.doc_ids):
                results.append((self.doc_ids[idx], float(score)))

        return results

    def batch_retrieve(self, queries: List[str], k: int = 20) -> List[List[Tuple[int, float]]]:
        """
        Batch retrieval for multiple queries.

        Args:
            queries: List of query strings
            k: Number of documents to retrieve per query

        Returns:
            List of retrieval results (one per query)
        """
        if self.index is None:
            print("ERROR: Index not built")
            return []

        # Encode queries (with is_query=True)
        query_embeddings = self.encode_texts(queries, is_query=True)
        query_embeddings = query_embeddings.astype(np.float32)

        # Normalize
        try:
            import faiss
            faiss.normalize_L2(query_embeddings)
        except ImportError:
            return []

        # Search
        scores, indices = self.index.search(query_embeddings, k)

        # Convert to results
        all_results = []
        for query_scores, query_indices in zip(scores, indices):
            results = []
            for idx, score in zip(query_indices, query_scores):
                if idx < len(self.doc_ids):
                    results.append((self.doc_ids[idx], float(score)))
            all_results.append(results)

        return all_results


def main():
    """Example usage of dense retriever."""
    # Example with dummy corpus
    dummy_corpus = {
        1: {'title': 'BERT for NLP', 'abstract': 'BERT is a transformer model for language understanding'},
        2: {'title': 'GPT for generation', 'abstract': 'GPT is a generative transformer model'},
        3: {'title': 'Computer vision with CNNs', 'abstract': 'CNNs for image classification tasks'}
    }

    print("Dense Retriever Example\n")

    # Initialize retriever with BGE
    retriever = DenseRetriever(model_name="BAAI/bge-large-en-v1.5")

    # Build index
    retriever.build_index(dummy_corpus, save_path="./test_index_bge")

    # Retrieve
    query = "transformer language model"
    results = retriever.retrieve(query, k=2)

    print(f"\nQuery: '{query}'")
    print("Top results:")
    for doc_id, score in results:
        print(f"  Doc {doc_id}: {dummy_corpus[doc_id]['title']} (score: {score:.4f})")


if __name__ == "__main__":
    main()
