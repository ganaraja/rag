# Chunking Strategy

LLM Bootcamp module on **chunking strategies**: how to split documents and text for retrieval, embeddings, and language model pipelines.

## Overview

Chunking is a core preprocessing step for RAG, search, and other LLM applications. This project walks through library choices and hands-on strategies for splitting text and documents effectively.

## Walkthroughs

There are **two walkthroughs** under `docs/notebooks`:


| #   | Walkthrough                                                                           | Description                                                                                                                                          |
| --- | ------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | **[01-library_comparison.md](docs/notebooks/01-library_comparison.md)**               | Comparison of libraries and frameworks for chunking and LLM workflows: LangChain, LlamaIndex, Semchunk, Chonkie, and Docling.                        |
| 2   | **[02-text_chunking_strategy.ipynb](docs/notebooks/02-text_chunking_strategy.ipynb)** | Hands-on notebook on **text chunking strategies**: why to split documents, model and retrieval constraints, and practical chunking with sample text. |


## Setup

- **Python:** 3.12
- **Package manager:** [uv](https://docs.astral.sh/uv/)

```bash
# From the project root (chunking_strategy)
uv sync
```

Run the notebook using the project’s virtual environment (e.g. select the `.venv` kernel in Jupyter/VS Code). For detailed setup (uv install, environment, Docker), see [docs/project-guide/lab_notes/basic-setup/](docs/project-guide/lab_notes/basic-setup/).

## Project structure

```
chunking_strategy/
├── docs/
│   ├── notebooks/          # Walkthrough 1 (library comparison) and 2 (text chunking)
│   ├── project-guide/       # Lab notes and setup
│   └── images/
├── src/svlearn_cs/          # Package code
├── pyproject.toml
└── README.md
```

