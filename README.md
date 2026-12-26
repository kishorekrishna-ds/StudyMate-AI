# 🎓 StudyMate AI

An end-to-end conversational AI tutor built using Retrieval-Augmented Generation (RAG), designed to answer academic questions using lecture materials with source attribution and persistent conversational memory.

## 📌 Project Overview

StudyMate AI explores how retrieval strategies, query decomposition and conversational memory can improve the reliability of LLM-generated academic responses.

The system was developed using 12 NLP lecture documents, processed into 308 searchable text chunks.

## Project Highlights

| Attribute | Details |
|---|---|
| Knowledge Base | 12 NLP lecture documents |
| Indexed Text Chunks | 308 |
| Language Model | Qwen2.5-3B-Instruct |
| Embedding Dimensions | 384 |
| Benchmark Questions | 50 |
| Experimental Configurations | 3 |
| Evaluation Metrics | 4 |
| Conversation Memory | PostgreSQL |

## 🚀 Key Features

- Hybrid retrieval combining FAISS and BM25
- Reciprocal Rank Fusion (RRF)
- Query decomposition for complex questions
- Contextual query rewriting for follow-up questions
- Persistent conversational memory using PostgreSQL
- Similarity-based relevance filtering
- Lecture source attribution
- Automated RAG evaluation using RAGAS
- FastAPI backend with a Gradio interface
- Personalised user greetings and session management

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[User Question] --> B[Gradio Interface]
    B --> C[FastAPI Backend]
    C --> D[Retrieve Conversation History]
    DB[(PostgreSQL)] --> D
    D --> E[Contextual Query Rewriting]
    E --> F{Relevance Gate}
    F -->|Rejected| G[Insufficient Information]
    F -->|Accepted| H[Query Decomposition]
    H --> I[FAISS Semantic Retrieval]
    H --> J[BM25 Keyword Retrieval]
    I --> K[Reciprocal Rank Fusion]
    J --> K
    K --> L[Retrieved Lecture Context]
    L --> M[Qwen2.5-3B-Instruct]
    M --> N[Generated Answer with Sources]
    N --> O[Save Conversation]
    G --> O
    O --> DB
    O --> P[Return Response via FastAPI]
    P --> Q[Display Answer in Gradio]
```

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Large Language Model | Qwen2.5-3B-Instruct |
| Embedding Model | all-MiniLM-L6-v2 |
| Deep Learning | PyTorch |
| Semantic Retrieval | FAISS |
| Keyword Retrieval | BM25 |
| Rank Fusion | Reciprocal Rank Fusion |
| Database | PostgreSQL (Neon) |
| Backend | FastAPI, Uvicorn |
| Frontend | Gradio |
| Evaluation Framework | RAGAS |
| LLM-as-a-Judge | OpenAI GPT-4o-mini |
| Evaluation Integration | LangChain |
| Model Integration | Hugging Face Transformers |
| Embedding Framework | Sentence Transformers |
| Container Configuration | Docker |
| Development Environment | Kaggle GPU |

## 📊 Evaluation and Benchmarking

Three retrieval configurations were evaluated using the same
50-question benchmark across four RAGAS metrics.

### Experiment 1 — Semantic Retrieval

FAISS-based retrieval using normalised sentence embeddings.

### Experiment 2 — Hybrid Retrieval

Combined semantic and keyword retrieval using Reciprocal Rank Fusion.

### Experiment 3 — Optimised Retrieval

Introduced query decomposition and refined generation instructions
to improve multi-concept question answering.

### Evaluation Results

| Metric | FAISS | Hybrid | Optimised |
|---|---:|---:|---:|
| Faithfulness | 0.6707 | 0.7274 | **0.7927** |
| Answer Relevancy | 0.8218 | 0.8074 | **0.8654** |
| Context Precision | 0.7074 | **0.7305** | 0.6488 |
| Context Recall | 0.6950 | 0.7376 | **0.7979** |

The benchmark contains 47 in-domain questions and 3 out-of-domain
questions. Out-of-domain rejection behaviour was also assessed
separately through relevance threshold experiments.

### Key Findings

Compared with the FAISS baseline, the optimised pipeline achieved:

- 18.19% relative improvement in faithfulness.
- 5.31% relative improvement in answer relevancy.
- 14.81% relative improvement in context recall.
- 8.28% relative decline in context precision.

Query decomposition improved evidence coverage while introducing
additional irrelevant context, highlighting a precision-recall trade-off.

GPT-4o-mini was used as an external evaluator through RAGAS.
The chatbot itself performs answer generation using Qwen.

## 🧠 Conversational Memory

StudyMate AI stores conversation history in PostgreSQL and retrieves
the latest six messages associated with each session.

Contextual query rewriting resolves references in follow-up questions.

**Example**

User: What is LoRA?

User: How does it reduce memory consumption?

Rewritten query: How does LoRA reduce memory consumption?

The rewritten question is passed through the retrieval pipeline.

## 🛡️ Hallucination Mitigation

A relevance gate evaluates the maximum semantic similarity between
the question and indexed lecture chunks.

A similarity threshold of 0.25 was selected through experimentation.

| Test | Result |
|---|---:|
| In-domain questions accepted | 46/47 |
| Out-of-domain questions rejected | 2/3 |

The gate reduces unsupported responses, although false positives
and false negatives remain possible.

## 📂 Repository Structure

```text
StudyMate-AI/
├── app.py
├── engine.py
├── functions.py
├── requirements.txt
├── Dockerfile
└── README.md
```

## ⚙️ Installation

Install the required dependencies.

```bash
pip install -r requirements.txt
```

The current configuration targets a CUDA-enabled environment.
A compatible PyTorch installation is required.

### Environment Variables

Configure the following environment variables before running the application.

| Variable | Description |
|---|---|
| `DATABASE_URL` | PostgreSQL database connection string |
| `DEMO_PASSWORD` | Password for Gradio authentication |

Store credentials securely using environment variables.

### Retrieval Artifacts

The application expects the following locally generated files.

```text
artifacts/
├── chunks.json
├── faiss_index.bin
└── bm25.pkl
```

University lecture materials and their derived retrieval artifacts
are excluded from this repository.

The retrieval artifacts and PostgreSQL conversation history table
must be prepared before launching the application.

### Run Application

```bash
python app.py
```

## ⚠️ Current Limitations

- Generated responses may contain factual inaccuracies.
- Complex questions can introduce irrelevant retrieved context.
- Similarity-based filtering cannot eliminate all hallucinations.
- Evaluation is limited to a 50-question academic benchmark.
- GPU resources are required for the current inference configuration.
- A fresh installation requires preparation of retrieval artifacts.
- Docker deployment has yet to be independently validated.

## 🔮 Future Improvements

- Cross-encoder reranking
- Adaptive relevance filtering
- Automated document ingestion
- Larger independent evaluation datasets
- Cloud deployment and inference optimisation

## 👨‍💻 Author

**Kishore Krishna Moorthy**

Master of Data Science  
The University of Western Australia

Areas of interest include Generative AI, AI Engineering,
Retrieval-Augmented Generation and LLM Evaluation.
