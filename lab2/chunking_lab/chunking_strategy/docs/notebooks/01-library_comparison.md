# Library and Framework Comparison

## Overview

We compare popular libraries used in building applications that manipulate, chunk, or interact with language model data. 

---

## 1. LangChain


| Feature                | Details                                                                     |
| ---------------------- | --------------------------------------------------------------------------- |
| **Specialization**     | Framework for orchestrating LLM workflows using chains and agents           |
| **Core Concepts**      | Prompts, Chains (sequential steps), Tools, Agents (dynamic decision makers) |
| **Chunking Relevance** | Provides `TextSplitter` utilities to segment documents for LLM input        |
| **Strengths**          | Highly modular, strong ecosystem, supports tools & memory                   |
| **Integrations**       | OpenAI, HuggingFace, Pinecone, FAISS, Weaviate, etc.                        |
| **Typical Use Cases**  | Chatbots, RAG systems, document QA, multi-agent reasoning                   |


---

## 2. LlamaIndex


| Feature                | Details                                                                            |
| ---------------------- | ---------------------------------------------------------------------------------- |
| **Specialization**     | Framework for connecting LLMs to structured and unstructured data                  |
| **Core Concepts**      | Indexes (Vector, Keyword, Tree), Query Engines, Document Nodes                     |
| **Chunking Relevance** | Focuses heavily on **index-aware chunking** via `TextSplitter` and node optimizers |
| **Strengths**          | Optimized for retrieval-based apps (e.g., RAG)                                     |
| **Integrations**       | LangChain, OpenAI, vector stores                                                   |
| **Typical Use Cases**  | Document retrieval, long-document Q&A, summarization                               |


---

## 3. Semchunk


| Feature                | Details                                                            |
| ---------------------- | ------------------------------------------------------------------ |
| **Specialization**     | Semantic chunking using tokenization and model-based approaches    |
| **Core Concepts**      | Tokenization, Semantic Segmentation, Overlap Control               |
| **Chunking Relevance** | Provides semantic chunking by analyzing text meaning and structure |
| **Strengths**          | Flexible chunking strategies, supports various tokenization models |
| **Integrations**       | GPT-4, cl100k_base, AutoTokenizer                                  |
| **Typical Use Cases**  | Semantic text segmentation, document analysis                      |


---

## 4. Chonkie


| Feature                | Details                                                                 |
| ---------------------- | ----------------------------------------------------------------------- |
| **Specialization**     | Semantic chunking with a focus on similarity thresholds                 |
| **Core Concepts**      | Embedding Models, Similarity Thresholds, Sentence Segmentation          |
| **Chunking Relevance** | Uses embedding models to determine chunk boundaries based on similarity |
| **Strengths**          | Customizable similarity thresholds, supports various embedding models   |
| **Integrations**       | minishlab/potion-base-8M                                                |
| **Typical Use Cases**  | Semantic segmentation, content analysis                                 |


---

## 5. Docling


| Feature                | Details                                                             |
| ---------------------- | ------------------------------------------------------------------- |
| **Specialization**     | Rule-based and structure-aware chunking for structured documents    |
| **Core Concepts**      | Hierarchical Chunking, Hybrid Chunking, Document Structure Parsing  |
| **Chunking Relevance** | Parses structured formats into logical elements for chunking        |
| **Strengths**          | Effective for structured documents like PDFs, Word, academic papers |
| **Integrations**       | HuggingFace Tokenizer, DocumentConverter                            |
| **Typical Use Cases**  | Structured document processing, academic paper analysis             |


