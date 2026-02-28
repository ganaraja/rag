# RAPTOR Summarizer

This folder implements **RAPTOR** (Recursive Abstractive Processing for Tree-Organized Retrieval): a hierarchical summarization pipeline that chunks a document, clusters chunks by embedding similarity, and builds a tree of summaries from leaves to root.

---

## Contents of This Folder

| File | Purpose |
|------|--------|
| `raptor_summarizer.py` | Main implementation: chunking, embedding, clustering, and bottom-up summarization. |
| `__init__.py` | Exposes `run_raptor` and `run_raptor_from_files`. |
| `RAPTOR_SUMMARIZER_README.md` | This document. |

The COSTAR prompt used for summarization lives in the project’s `prompts/raptor_summarizer.md`.

---

## Overall Flow

Entry points:

- **`run_raptor_from_files()`** — For each `.txt` in an input folder, runs RAPTOR and writes root summary, per-level summaries, and tree JSON to an output folder.
- **`run_raptor(text)`** — Runs RAPTOR on a single document string and returns a dict (no file I/O).

High-level pipeline for one document:

```mermaid
flowchart TB
    subgraph Input
        A[Document text]
    end

    subgraph Pipeline
        B[Split into chunks]
        C[Compute tree depth k]
        D[Embed chunks]
        E[Build cluster tree]
        F[Summarize bottom-up]
    end

    subgraph Output
        G[Root summary + level summaries + tree]
    end

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
```

**Step summary:**

1. **Chunk** — Document → list of chunks via Docling `HybridChunker` (markup-based, ~`chunk_size` tokens).
2. **Compute k** — Choose depth `k` so that `clusters_per_level^k >= n_chunks` (e.g. 2 clusters per level → binary tree).
3. **Embed** — Each chunk → L2-normalized vector via a sentence-transformers model.
4. **Build tree** — Recursive KMeans assigns each chunk to a path of length `k`; convert paths to `tree[level][cluster_id]` = list of chunk indices.
5. **Summarize bottom-up** — Level `k` (leaves): summarize concatenated chunk texts per cluster. Levels `k-1` down to 0: summarize concatenated child summaries. Root = level 0, one summary.

Result: one root summary, plus per-level, per-cluster summaries and the cluster tree structure.

---

## Flow 1: File-Based Entry (`run_raptor_from_files`)

```mermaid
flowchart LR
    subgraph Input
        I[input_folder]
    end

    subgraph Loop
        L[List .txt files]
        R[Read file text]
        RP[run_raptor]
        W[Write outputs]
    end

    subgraph Output
        O[output_folder]
    end

    I --> L
    L --> R
    R --> RP
    RP --> W
    W --> O
```

- Iterates over every `.txt` in `input_folder`.
- For each file: reads text → calls `run_raptor(text, model_name=model_name)` → writes:
  - `{output_folder}/{base}_raptor_root.txt` — root summary
  - `{output_folder}/{base}/level_{L}/cluster_{id:04d}.txt` — summary for level `L`, cluster `id`
  - `{output_folder}/{base}/tree.json` — `k`, `n_chunks`, and `tree` (chunk index lists per level/cluster).

---

## Flow 2: Chunking (`split_into_docling_chunks`)

Document → list of chunk strings using Docling’s markup-based chunker; boundaries follow document structure (e.g. paragraphs, sections) from the converted markup.

```mermaid
flowchart TB
    subgraph Input
        T[Raw document text]
    end

    subgraph Docling
        TF[Write to temp .md file]
        CV[DocumentConverter.convert]
        CH[HybridChunker.chunk]
        TX[Extract chunk.text]
    end

    subgraph Output
        C[List of chunk strings]
    end

    T --> TF
    TF --> CV
    CV --> CH
    CH --> TX
    TX --> C
```

- **Temp file**: Text is written to a temporary `.md` file (Docling expects a source path).
- **Convert**: `DocumentConverter().convert(source=path)` produces a Docling document.
- **Chunk**: `HybridChunker(max_tokens=chunk_size).chunk(dl_doc=doc)` returns chunk objects.
- **Output**: `[chunk.text for chunk in chunks]`. Temp file is removed in a `finally` block.

Chunk size is set by config `raptor_summarization.chunk_size` (default 1000 tokens).

---

## Flow 3: Tree Depth (`compute_k`)

We need a depth `k` so that the number of leaf clusters is at least the number of chunks.

```mermaid
flowchart TB
    subgraph Input
        N[num_chunks]
        B[clusters_per_level]
    end

    subgraph Logic
        K[k = 0]
        LOOP{clusters_per_level^k < num_chunks?}
        INC[k += 1]
        RET[return max 1 k]
    end

    N --> K
    B --> LOOP
    K --> LOOP
    LOOP -->|Yes| INC
    INC --> LOOP
    LOOP -->|No| RET
```

- **Formula**: Smallest `k` such that `clusters_per_level^k >= num_chunks`.
- **Example**: 50 chunks, 2 per level → 2^5=32 < 50, 2^6=64 ≥ 50 → `k = 6`. So we get 6 levels and 64 leaf clusters (some may be empty).

---

## Flow 4: Embeddings (`get_embeddings`)

Chunks are turned into L2-normalized vectors for clustering.

```mermaid
flowchart TB
    subgraph Input
        TEXTS[List of chunk strings]
    end

    subgraph Model
        ST[Lazy-load SentenceTransformer]
        EN[encode with normalize_embeddings True]
    end

    subgraph Output
        EMB[Float32 array shape n_chunks x dim]
    end

    TEXTS --> ST
    ST --> EN
    EN --> EMB
```

- **Model**: Config `embedding_model` (e.g. `sentence-transformers/all-MiniLM-L6-v2`), loaded once and cached.
- **Encode**: `model.encode(texts, batch_size=..., normalize_embeddings=True)`.
- **Output**: One row per chunk; rows are unit length for cosine similarity / KMeans.

---

## Flow 5: Cluster Tree (`build_cluster_tree`)

Two phases: (A) assign each chunk a **path** of length `k` via recursive KMeans; (B) turn paths into **level-indexed clusters** `tree[level][cluster_id]` = list of chunk indices.

### 5a. Recursive path assignment (`recurse`)

Each chunk gets a path `[b0, b1, ..., b_{k-1}]` where `b_i` is the branch index (0 to `clusters_per_level - 1`) at level `i`.

```mermaid
flowchart TB
    subgraph Input
        IDX[indices at current node]
        LV[level]
        PREFIX[path_prefix length = level]
    end

    subgraph Base
        LK{level == k?}
        WRITE[Write path_prefix to paths for all indices]
        EMPTY{len indices == 0?}
        ONE{len indices == 1?}
        PAD[path_prefix + zeros to length k]
    end

    subgraph Recurse
        KM[KMeans n_clusters_per_level on embeddings]
        SPLIT[Split indices by label]
        REC[recurse per child with path_prefix + branch]
    end

    IDX --> LK
    LV --> LK
    PREFIX --> LK
    LK -->|Yes| WRITE
    LK -->|No| EMPTY
    EMPTY -->|Yes| STOP([return])
    EMPTY -->|No| ONE
    ONE -->|Yes| PAD
    ONE -->|No| KM
    KM --> SPLIT
    SPLIT --> REC
```

- **Level = k**: Leaf; store `path_prefix` (length k) for every chunk in `indices`.
- **Empty indices**: Return.
- **Single chunk**: Assign path `path_prefix + [0]*(k - level)` so path length is k.
- **Else**: Run KMeans on `embeddings[indices]` with `n_clusters = clusters_per_level`. For each branch `c`, recurse with indices that got label `c`, `level+1`, and `path_prefix + [c]`.

Initial call: `recurse(list(range(n)), 0, [])` (all chunks at root).

### 5b. Paths → level/cluster structure

After `recurse`, each chunk has a path. We build `tree[level][cluster_id]`:

```mermaid
flowchart TB
    subgraph Input
        PATHS[paths chunk_idx to list length k]
    end

    subgraph Build
        FORLEVEL[For level 0 to k]
        NODES[n_nodes = clusters_per_level^level]
        FORCHUNK[For each chunk_idx path]
        CID[cluster_id from path 0 to level-1]
        APPEND[Append chunk_idx to clusters_at_level cluster_id]
    end

    subgraph Output
        TREE[tree level cluster_id = list of chunk indices]
    end

    PATHS --> FORLEVEL
    FORLEVEL --> NODES
    NODES --> FORCHUNK
    FORCHUNK --> CID
    CID --> APPEND
    APPEND --> TREE
```

- **cluster_id at level L**: Interpret first `L` elements of path as digits in base `clusters_per_level`: `cluster_id = path[0]*B^(L-1) + ... + path[L-1]`.
- Result: `tree[level][cluster_id]` is the list of chunk indices in that cluster (some clusters may be empty).

---

## Flow 6: Bottom-Up Summarization

Summaries are created from the leaf level to the root. Each cluster’s summary is produced by summarizing either its chunk texts (at level k) or its children’s summaries (at levels k-1 down to 0).

```mermaid
flowchart TB
    subgraph Levels
        LK[Level k leaves]
        LKM1[Level k-1]
        L0[Level 0 root]
    end

    subgraph At each cluster
        CONTENT[Content: chunk texts or child summaries]
        LONG{Combined length > max_input_tokens?}
        DIRECT[summarize_text combined]
        SPLIT[Split content_parts in half]
        RECSUM[summarize_cluster_content each half]
        MERGE[summarize_text left + right summaries]
    end

    LK --> CONTENT
    CONTENT --> LONG
    LONG -->|No| DIRECT
    LONG -->|Yes| SPLIT
    SPLIT --> RECSUM
    RECSUM --> MERGE
    DIRECT --> NEXT[Store summary for this cluster]
    MERGE --> NEXT
    NEXT --> LKM1
    LKM1 --> L0
```

- **Level k**: For each cluster, `content_parts = [chunks[i] for i in chunk_indices]`. Then `summarize_cluster_content(content_parts, ...)`.
- **Levels k-1 … 0**: For each cluster, `content_parts` = summaries of its children (from the already-computed level below). Again `summarize_cluster_content(content_parts, ...)`.
- **`summarize_cluster_content`**: Concatenates `content_parts` with `"\n\n"`. If total tokens ≤ `max_input_tokens`, calls `summarize_text(combined, ...)`. Otherwise recursively summarizes left and right halves, then summarizes the two summaries with `summarize_text`.
- **`summarize_text`**: Single LLM call with the COSTAR prompt from `prompts/raptor_summarizer.md` (min/max token range). Returns one summary string.

Summaries are stored in `level_summaries[level][cluster_id]`; `level_summaries[0][0]` is the root summary.

---

## Configuration

Read from `config["raptor_summarization"]` (e.g. in project `config.yaml`):

| Key | Meaning | Example |
|-----|--------|--------|
| `model` | LLM for summarization | `gpt-5` |
| `chunk_size` | Max tokens per chunk (Docling) | `1000` |
| `clusters_per_level` | Branching factor (e.g. 2 = binary tree) | `2` |
| `summary_size` | Target summary length in tokens | `500` |
| `embedding_model` | Sentence-transformers model name | `sentence-transformers/all-MiniLM-L6-v2` |

---

## Output Layout (from `run_raptor_from_files`)

For a file `my_doc.txt` and `output_folder = "data/raptor_summaries"`:

- `data/raptor_summaries/my_doc_raptor_root.txt` — root summary.
- `data/raptor_summaries/my_doc/level_0/` — one file for the single root cluster (if written).
- `data/raptor_summaries/my_doc/level_1/`, … — one file per cluster at that level (`cluster_0000.txt`, …).
- `data/raptor_summaries/my_doc/tree.json` — `k`, `n_chunks`, and `tree` (list per level of lists of chunk-index lists).

`run_raptor()` returns a dict with `root_summary`, `level_summaries`, `k`, `n_chunks`, and `tree` and does not write files.
