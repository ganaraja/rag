#  -------------------------------------------------------------------------------------------------
#   Copyright (c) 2016-2025.  SupportVectors AI Lab
#   This code is part of the training material and, therefore, part of the intellectual property.
#   It may not be reused or shared without the explicit, written permission of SupportVectors.
#
#   Use is limited to the duration and purpose of the training at SupportVectors.
#
#   Author: SupportVectors AI Training Team
#  -------------------------------------------------------------------------------------------------
"""
RAPTOR summarization: hierarchical clustering and summarization of document chunks.
Creates leaf chunks, clusters them in a binary tree (2^k leaves), and summarizes
each cluster at each level from leaves to root.
"""
import os
import json
import time
import tempfile
import tiktoken
from typing import List, Dict, Any, Optional

import numpy as np
from sklearn.cluster import KMeans
import openai
import instructor
from pydantic import BaseModel, Field
from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker

from advanced_chunking import config

# Config (support both dict and object-style config)
try:
    _cfg = config["raptor_summarization"]
except (KeyError, TypeError):
    _cfg = {}
if hasattr(_cfg, "get"):
    _get = _cfg.get
else:

    def _get(key: str, default=None):
        return getattr(_cfg, key, default)
model = _get("model", "gpt-4o-mini")
chunk_size = _get("chunk_size", 1000)
clusters_per_level = _get("clusters_per_level", 2)
summary_size = _get("summary_size", 500)
embedding_model = _get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")

# Prompt path: same pattern as abstractive_summarization (run from project root)
_prompt_paths = [
    "prompts/raptor_summarizer.md",
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "prompts", "raptor_summarizer.md"),
]
_summarizer_prompt_template = None
for _p in _prompt_paths:
    _abs = os.path.abspath(_p)
    if os.path.isfile(_abs):
        with open(_abs, "r", encoding="utf-8") as f:
            _summarizer_prompt_template = f.read()
        break
if _summarizer_prompt_template is None:
    raise FileNotFoundError("Could not find prompts/raptor_summarizer.md")

client = instructor.patch(openai.OpenAI())

converter = DocumentConverter()
chunker = HybridChunker(max_tokens=chunk_size)


class Summary(BaseModel):
    """Pydantic model for a single cluster summary from the LLM."""

    summary: str = Field(
        description="A concise summary of the given cluster content meeting the token length requirement."
    )


def count_tokens(text: str) -> int:
    """Count the number of tokens in the given text.

    Uses tiktoken with cl100k_base encoding; falls back to character heuristic
    if encoding fails.

    Args:
        text: The string to count tokens for.

    Returns:
        The number of tokens in the text.
    """
    try:
        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    except Exception:
        return len(text) // 4


def split_into_docling_chunks(text: str) -> List[str]:
    """Split text into chunks using Docling HybridChunker.

    Writes text to a temporary file, converts to a Docling document, then
    chunks by the configured max_tokens (chunk_size). Uses document markup
    (structure) for chunk boundaries, not semantic similarity.

    Args:
        text: The document text to split.

    Returns:
        A list of chunk strings.
    """
    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".md", encoding="utf-8") as temp_file:
        temp_file.write(text)
        temp_file_path = temp_file.name
    try:
        doc = converter.convert(source=temp_file_path).document
        chunks = list(chunker.chunk(dl_doc=doc))
        return [chunk.text for chunk in chunks]
    finally:
        os.remove(temp_file_path)


_sentence_transformer = None


def _get_sentence_transformer():
    """Lazy-load and return the sentence transformer model.

    Returns:
        The cached SentenceTransformer instance for the configured embedding model.
    """
    global _sentence_transformer
    if _sentence_transformer is None:
        from sentence_transformers import SentenceTransformer
        _sentence_transformer = SentenceTransformer(embedding_model)
    return _sentence_transformer


def get_embeddings(texts: List[str], batch_size: int = 100) -> np.ndarray:
    """Compute L2-normalized embeddings for a list of texts.

    Uses the configured sentence transformer model (English). Embeddings are
    unit-length for use with cosine similarity or dot product.

    Args:
        texts: List of strings to embed.
        batch_size: Number of texts to encode per batch. Defaults to 100.

    Returns:
        A float32 array of shape (len(texts), embedding_dim) with L2-normalized rows.
    """
    st = _get_sentence_transformer()
    embeddings = st.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 20,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.asarray(embeddings, dtype=np.float32)


def compute_k(
    num_chunks: int,
    clusters_per_level: int = 2,
) -> int:
    """Compute the number of tree levels so that leaf count >= num_chunks.

    Chooses the smallest k such that clusters_per_level^k >= num_chunks, so
    every chunk can be assigned to at least one leaf cluster.

    Args:
        num_chunks: Number of document chunks (leaf items).
        clusters_per_level: Branching factor per level (e.g. 2 for binary tree).
            Defaults to 2.

    Returns:
        The number of levels k (at least 1). Leaf count will be
        clusters_per_level^k.
    """
    if num_chunks <= 0:
        return 0
    k = 0
    while (clusters_per_level ** k) < num_chunks:
        k += 1
    return max(1, k)


def build_cluster_tree(
    embeddings: np.ndarray,
    k: int,
    n_clusters_per_level: int = 2,
) -> List[List[List[int]]]:
    """Build a hierarchical cluster tree from chunk embeddings.

    Assigns each chunk to a path of length k (one cluster per level). Level 0
    has 1 cluster (all chunks), level 1 has n_clusters_per_level, and level k
    has n_clusters_per_level^k clusters. Uses recursive KMeans with
    n_clusters=n_clusters_per_level at each split.

    Args:
        embeddings: Array of shape (n_chunks, embedding_dim); e.g. from
            get_embeddings().
        k: Number of levels (depth). Leaf count is n_clusters_per_level^k.
        n_clusters_per_level: Number of children per node. Defaults to 2.

    Returns:
        A list of length k+1. result[level] is a list of cluster lists:
        result[level][cluster_id] is the list of chunk indices in that cluster.
    """
    n = len(embeddings)  # number of chunks (one embedding per chunk)
    # paths[chunk_idx] = list of length k: branch taken at each level (0..k-1)
    paths: List[List[int]] = [[] for _ in range(n)]

    def recurse(indices: List[int], level: int, path_prefix: List[int]) -> None:
        """Assign a tree path to each chunk in this subtree via recursive KMeans.

        The tree has levels 0 (root) through k (leaves). Each node is identified
        by the path from the root: path_prefix has length `level` and contains
        the branch index (0 to n_clusters_per_level-1) taken at each step.
        This function partitions the chunks in `indices` by KMeans, then
        recurses into each child; at level k it writes the full path into
        `paths` for every chunk in `indices`.

        Args:
            indices: Chunk indices that belong to the current node. Each value
                is in range(0, number_of_chunks); same length as embeddings.
            level: Current depth. 0 = root, k = leaf.
            path_prefix: Path from root to this node: path_prefix[i] is the
                branch index at level i. Length equals `level`.
        """
        if level == k:
            for idx in indices:
                paths[idx] = path_prefix.copy()
            return
        if len(indices) == 0:
            return
        if len(indices) == 1:
            paths[indices[0]] = (path_prefix + [0] * (k - level)).copy()
            return
        sub_emb = embeddings[indices]
        kmeans = KMeans(n_clusters=n_clusters_per_level, random_state=42, n_init=10)
        labels = kmeans.fit_predict(sub_emb)
        for c in range(n_clusters_per_level):
            child_indices = [indices[j] for j in range(len(indices)) if labels[j] == c]
            recurse(child_indices, level + 1, path_prefix + [c])

    recurse(list(range(n)), 0, [])

    # Build level -> cluster_id -> chunk indices
    level_clusters: List[Dict[int, List[int]]] = []
    for level in range(k + 1):
        n_nodes = n_clusters_per_level ** level
        clusters_at_level: Dict[int, List[int]] = {i: [] for i in range(n_nodes)}
        for chunk_idx, path in enumerate(paths):
            # path has length k; at level L we use first L elements to get cluster id
            cluster_id = 0
            for d in range(level):
                cluster_id = cluster_id * n_clusters_per_level + path[d]
            clusters_at_level[cluster_id].append(chunk_idx)
        level_clusters.append(clusters_at_level)

    # Convert to list of lists for consistent indexing
    result: List[List[List[int]]] = []
    for level in range(k + 1):
        n_nodes = n_clusters_per_level ** level
        result.append([level_clusters[level][i] for i in range(n_nodes)])
    return result


def summarize_text(
    content: str,
    model_name: str,
    min_tokens: int,
    max_tokens: int,
) -> str:
    """Summarize a single content string using the COSTAR RAPTOR prompt.

    Args:
        content: The text to summarize (one cluster's content).
        model_name: LLM model name for chat completions.
        min_tokens: Minimum token length for the summary.
        max_tokens: Maximum token length for the summary.

    Returns:
        The generated summary string.
    """
    system_prompt = _summarizer_prompt_template.format(
        min_tokens=min_tokens,
        max_tokens=max_tokens,
    )
    result = client.chat.completions.create(
        model=model_name,
        response_model=Summary,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
    )
    return result.summary


def summarize_cluster_content(
    content_parts: List[str],
    model_name: str,
    summary_size_target: int,
    max_input_tokens: int = 12000,
) -> str:
    """Summarize one cluster by combining its content parts.

    Concatenates content_parts and summarizes with the COSTAR prompt. If the
    combined length exceeds max_input_tokens, recursively summarizes left and
    right halves then summarizes their summaries.

    Args:
        content_parts: List of text segments (chunk texts or child summaries).
        model_name: LLM model name for summarization.
        summary_size_target: Target length in tokens for the output summary.
        max_input_tokens: Maximum input tokens before splitting. Defaults to
            12000.

    Returns:
        A single summary string for the cluster.
    """
    combined = "\n\n".join(content_parts)
    total_tokens = count_tokens(combined)
    min_tok = max(50, summary_size_target - 100)
    max_tok = summary_size_target + 100

    if total_tokens <= max_input_tokens:
        return summarize_text(combined, model_name, min_tok, max_tok)

    # Recursively summarize long content
    mid = len(content_parts) // 2
    left = summarize_cluster_content(
        content_parts[:mid], model_name, summary_size_target // 2, max_input_tokens
    )
    right = summarize_cluster_content(
        content_parts[mid:], model_name, summary_size_target // 2, max_input_tokens
    )
    return summarize_text(
        f"{left}\n\n{right}", model_name, min_tok, max_tok
    )


def run_raptor(
    text: str,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Run RAPTOR on a single document: chunk, cluster, and summarize hierarchically.

    (1) Chunks the document into leaf chunks of chunk_size tokens.
    (2) Embeds chunks and builds a hierarchical cluster tree (e.g. 2 clusters
        per level, k levels).
    (3) Summarizes each cluster at each level from leaves to root.
    (4) Returns the root summary and full tree; does not write files.

    Args:
        text: The full document text.
        model_name: LLM model for summarization. If None, uses config default.

    Returns:
        A dict with keys: root_summary (str), level_summaries (list of list of
        str or None), k (int), n_chunks (int), tree (list of list of list of
        int). For empty input, root_summary is "" and levels/chunks may be
        empty.
    """
    model_name = model_name or model
    chunks = split_into_docling_chunks(text)
    n_chunks = len(chunks)
    if n_chunks == 0:
        return {"root_summary": "", "levels": [], "chunks": 0}

    k = compute_k(n_chunks, clusters_per_level)
    print(f"Document: {n_chunks} chunks, k={k} levels, {clusters_per_level}^k={clusters_per_level**k} leaf clusters")

    embeddings = get_embeddings(chunks)
    tree = build_cluster_tree(embeddings, k, clusters_per_level)

    # level_summaries[level][cluster_id] = summary text
    level_summaries: List[List[Optional[str]]] = []
    n_per_level = [clusters_per_level ** level for level in range(k + 1)]

    # Bottom-up: from level k (leaves) to level 0 (root)
    for level in range(k, -1, -1):
        summaries_at_level: List[Optional[str]] = [None] * n_per_level[level]
        for cluster_id in range(n_per_level[level]):
            chunk_indices = tree[level][cluster_id]
            if not chunk_indices:
                continue
            if level == k:
                content_parts = [chunks[i] for i in chunk_indices]
            else:
                # Children summaries were just inserted at level_summaries[0] (level L+1)
                child_summaries = level_summaries[0]
                content_parts = []
                for c in range(clusters_per_level):
                    child_id = cluster_id * clusters_per_level + c
                    if child_id < len(child_summaries) and child_summaries[child_id]:
                        content_parts.append(child_summaries[child_id])
                if not content_parts:
                    continue
            summary_size_here = max(100, summary_size // (level + 1))
            try:
                summary_text = summarize_cluster_content(
                    content_parts, model_name, summary_size_here
                )
                summaries_at_level[cluster_id] = summary_text
                print(f"Level {level} cluster {cluster_id}: {len(chunk_indices)} items -> {count_tokens(summary_text)} tokens")
            except Exception as e:
                print(f"Error summarizing level {level} cluster {cluster_id}: {e}")
            time.sleep(0.5)
        level_summaries.insert(0, summaries_at_level)

    root_summary = level_summaries[0][0] if level_summaries and level_summaries[0] else ""

    return {
        "root_summary": root_summary,
        "level_summaries": level_summaries,
        "k": k,
        "n_chunks": n_chunks,
        "tree": tree,
    }


def run_raptor_from_files(
    input_folder: str = "data/input",
    output_folder: str = "data/raptor_summaries",
    model_name: Optional[str] = None,
) -> None:
    """Run RAPTOR on every .txt file in input_folder and write results.

    For each .txt file: runs run_raptor(), then writes the root summary to
    {output_folder}/{base}_raptor_root.txt, level summaries to
    {output_folder}/{base}/level_{L}/cluster_{id:04d}.txt, and cluster tree
    to {output_folder}/{base}/tree.json.

    Args:
        input_folder: Directory containing .txt files. Defaults to "data/input".
        output_folder: Directory for RAPTOR outputs. Defaults to
            "data/raptor_summaries".
        model_name: LLM model for summarization. If None, uses config default.

    Returns:
        None.
    """
    os.makedirs(output_folder, exist_ok=True)
    model_name = model_name or model

    for filename in os.listdir(input_folder):
        if not filename.endswith(".txt"):
            continue
        file_path = os.path.join(input_folder, filename)
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
        except Exception as e:
            print(f"Error reading {filename}: {e}")
            continue

        print(f"Processing {filename} ({count_tokens(text)} tokens)")
        result = run_raptor(text, model_name=model_name)

        base = os.path.splitext(filename)[0]
        root_path = os.path.join(output_folder, f"{base}_raptor_root.txt")
        with open(root_path, "w", encoding="utf-8") as f:
            f.write(result["root_summary"] or "")

        level_summaries = result.get("level_summaries", [])
        for level, summaries in enumerate(level_summaries):
            for cluster_id, summary_text in enumerate(summaries):
                if summary_text is None:
                    continue
                level_dir = os.path.join(output_folder, base, f"level_{level}")
                os.makedirs(level_dir, exist_ok=True)
                with open(
                    os.path.join(level_dir, f"cluster_{cluster_id:04d}.txt"),
                    "w",
                    encoding="utf-8",
                ) as f:
                    f.write(summary_text)

        tree_path = os.path.join(output_folder, base, "tree.json")
        os.makedirs(os.path.dirname(tree_path), exist_ok=True)
        # Serialize tree without numpy
        tree_serializable = [
            [[int(x) for x in cluster] for cluster in level]
            for level in result["tree"]
        ]
        with open(tree_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "k": result["k"],
                    "n_chunks": result["n_chunks"],
                    "tree": tree_serializable,
                },
                f,
                indent=2,
            )
        print(f"Wrote {root_path} and level summaries under {output_folder}/{base}/")


if __name__ == "__main__":
    run_raptor_from_files()
