# Advanced Text Embeddings

## Overview

This project delves into advanced text embedding techniques that go beyond simple sentence encoders. It focuses on three main approaches: Matryoshka embeddings, ColBERT embeddings, and SPLADE embeddings. These techniques are designed to efficiently capture and process the hierarchical and contextual nature of natural language text, making them suitable for a wide range of applications.

## Key Features

- **Diverse Techniques**: The project explores multiple embedding techniques, each with unique strengths and applications.
- **Efficiency and Scalability**: Both Matryoshka and ColBERT embeddings offer efficient processing and scalability for large datasets.
- **Performance**: These embeddings maintain high performance levels, even when optimized for specific tasks.
- **Contextual Relevance**: SPLADE embeddings offer a significant improvement to sparse embeddings by providing contextually relevant additional tokens to the sparse embedding vector.

## Typical Sentence BERT Fine-Tuning

Before delving into advanced techniques like Matryoshka embeddings, it's essential to understand the typical fine-tuning process for a Sentence BERT encoder using contrastive learning. This process involves the following steps:

1. **Model Initialization**: A Sentence Transformer model, such as `sentence-transformers/all-MiniLM-L6-v2`, is initialized and loaded onto the appropriate device (MPS, CUDA, or CPU).

2. **Data Preparation**: The training and testing data consist of text chunks labeled with subjects like biology, physics, and history. The data is converted into a suitable dataset format, sampled for balance, and transformed into pairs of sentences with similarity scores.

3. **Loss Function**: The `CoSENTLoss`, a contrastive loss, is employed to encourage similar sentences to have similar embeddings.

4. **Training Configuration**: Training arguments are set, including the output directory, learning rate, batch sizes, and other parameters. The training is configured to save only the best model checkpoint based on cosine accuracy.

5. **Evaluation**: An evaluator assesses the model's performance before and after training using a subset of the test dataset.

6. **Training Process**: The training loop is executed, and the model's performance is evaluated again after training to measure improvements.

7. **Training Time**: The total training time is calculated and printed.

This typical fine-tuning process serves as a foundation for understanding more advanced techniques like Matryoshka embeddings, which further enhance the ability to capture information in truncated dimensions. The following sections will delve into these advanced methods.

## Matryoshka Embeddings

Matryoshka embeddings are designed to encapsulate significant information in the initial dimensions, allowing for efficient representation and processing of data even when truncated. This is particularly useful for capturing the hierarchical nature of natural language text.

### Key Features

- **Variable Size**: Matryoshka embeddings can be truncated to different sizes, allowing for flexibility in storage and processing.
- **Efficiency**: They enable efficient shortlisting and reranking by using smaller embeddings for initial tasks and larger ones for detailed analysis.
- **Scalability**: They allow for scaling solutions to desired storage costs and processing speeds.

### Training Process

The training process involves using a base model (`microsoft/mpnet-base`) and fine-tuning it with a dataset of subject chunks labeled as biology, physics, and history. The training utilizes `MatryoshkaLoss`, which evaluates the quality of embeddings at multiple dimensions, ensuring that truncated embeddings remain effective.

### Loss Functions

- **CoSENTLoss**: A contrastive loss used to measure the similarity between sentence embeddings, encouraging similar sentences to have similar embeddings.
- **MatryoshkaLoss**: An extension of the base loss to accommodate the hierarchical nature of Matryoshka embeddings, evaluating them at multiple specified dimensions.

### Evaluation

The models are evaluated before and after training using a binary accuracy evaluator. The evaluation demonstrates that the fine-tuned models continue to perform well at lower dimensions, maintaining a high `f1 score` even when reduced to 2 dimensions.

## ColBERT Embeddings

ColBERT (Contextualized Late Interaction over BERT) embeddings are designed to efficiently handle large-scale information retrieval tasks by leveraging contextualized embeddings. They allow for fine-grained interaction between query and document embeddings, making them suitable for complex retrieval scenarios.

### Key Features

- **Contextualized Interaction**: ColBERT embeddings enable detailed interaction between queries and documents, enhancing retrieval accuracy.
- **Scalability**: They are optimized for large-scale retrieval tasks, maintaining performance across extensive datasets.

### Usage

The `02-colbert_usage.ipynb` notebook provides an in-depth look at the usage of the ColBERT model for text embeddings. It covers model setup, data processing, and inference and evaluation steps.

## SPLADE Embeddings

SPLADE (Sparse Lexical and Expansion Model) is designed to enhance information retrieval by combining the strengths of sparse and dense vector representations. It leverages pretrained language models to improve sparse vector embeddings, allowing for more efficient and accurate search results.

### Key Features

- **Sparse and Dense Fusion**: SPLADE merges sparse and dense retrieval methods, retaining the efficiency of traditional sparse vectors while incorporating semantic understanding.
- **BERT Architecture**: Utilizes BERT's bidirectional context to understand semantic meanings, crucial for generating meaningful embeddings.
- **Masked Language Modeling**: Employs BERT's MLM head to generate logits for each token, transforming them into sparse vectors that emphasize relevant terms.
- **Contextual Relevance**: Offers a significant improvement to sparse embeddings by providing contextually relevant additional tokens to the sparse embedding vector.

### Practical Implementation

SPLADE embeddings can be implemented using the `fastembed` library, which provides tools for creating and manipulating these embeddings. The process involves:

1. **Model Loading**: Load a SPLADE model, such as `prithivida/Splade_PP_en_v1`.
2. **Embedding Generation**: Generate sparse embeddings for documents, which include weights and indices for tokens.
3. **Token Analysis**: Analyze the generated embeddings to understand token importance and term expansion.

## Observations

- **Term Expansion**: SPLADE generates more tokens than present in the original document, capturing context by adding related tokens.
- **Design Choices**: Weights are not normalized, and tokens are included only if present in the model's vocabulary.

## References

- [Matryoshka Representation Learning - Original Paper](https://arxiv.org/abs/2205.13147)
- [Matryoshka Embeddings - Sentence Transformers Documentation](https://sbert.net/examples/sentence_transformer/training/matryoshka/README.html)
- [MatryoshkaLoss Implementation on GitHub](https://github.com/UKPLab/sentence-transformers/blob/master/sentence_transformers/losses/MatryoshkaLoss.py)
- [ColBERT Research Paper](https://arxiv.org/abs/2004.12832)
- [ColBERT: A Complete Guide](https://medium.com/@varun030403/colbert-a-complete-guide-1552468335ae)
- [Introducing Answer.ai's ColBERT Model in Vespa](https://blog.vespa.ai/introducing-answerai-colbert-small)
- [Exploring ColBERT for Similarity Search](https://zilliz.com/learn/explore-colbert-token-level-embedding-and-ranking-model-for-similarity-search)
- [ColBERT and Late Interaction Overview](https://jina.ai/news/what-is-colbert-and-late-interaction-and-why-they-matter-in-search)
- [How to Generate ColBERT Multivectors with FastEmbed](https://qdrant.tech/documentation/fastembed/fastembed-colbert/)
- [Pinecone article on SPLADE](https://www.pinecone.io/learn/splade/)
- [FastEmbed library documentation for SPLADE](https://qdrant.tech/documentation/fastembed/fastembed-splade/)

