# mini-RAG: a Langflow RAG system over Wikipedia

A Retrieval-Augmented Generation (RAG) question-answering system built in [Langflow](https://www.langflow.org/). It answers questions using **only** passages retrieved from the [rag-mini-wikipedia](https://huggingface.co/datasets/rag-datasets/rag-mini-wikipedia) dataset, and says *"I don't know"* when the answer isn't in the documents.

The whole stack is free: embeddings run locally, the vector store is local, and the LLM runs on Groq's free tier.

> **Status:** the RAG pipeline is complete. An automated evaluation suite (pytest + DeepEval) is in progress. See [Testing](#testing-roadmap).

---

## How it works

The project has two flows inside one Langflow canvas.

### 1. Ingestion: load the documents once

```mermaid
flowchart LR
    A[File<br/>passages.txt] --> B[Split Text<br/>chunk 1000, overlap 200]
    B -->|Chunks| C[(Chroma DB<br/>ingestion)]
    E[HuggingFace Embeddings<br/>bge-small-en-v1.5<br/>localhost:8080] -->|Embeddings| C
    C --> D[(Persisted collection<br/>on disk)]
```

The passages are split into overlapping chunks. Chroma sends each chunk to the embedding model, gets back a 384-dimension vector, and stores the vector next to the original text on disk.

### 2. Question answering: runs on every question

```mermaid
flowchart LR
    Q[Chat Input<br/>user question] -->|Search Query| R[(Chroma DB<br/>search, top-k = 4)]
    E[HuggingFace Embeddings<br/>same model] -->|Embedding| R
    R -->|DataFrame| P[Parse DataFrame<br/>chunks to text]
    P -->|context| T[Prompt]
    Q -->|question| T
    T --> L[Groq LLM<br/>openai/gpt-oss-20b]
    L --> O[Chat Output]
```

The question is embedded with the **same** model, Chroma returns the 4 most similar chunks, and the prompt gives the LLM those chunks as context together with the question. A system prompt tells the model to answer only from that context.

The search uses a second Chroma component that points to the same persisted collection. That way, asking a question never re-runs the ingestion or re-embeds the documents.

---

## Tech stack

| Part | Choice | Why |
|---|---|---|
| Orchestration | Langflow | Visual, inspectable RAG pipeline that's also callable through its API |
| Dataset | `rag-datasets/rag-mini-wikipedia` | 3,200 Wikipedia passages plus 918 question/answer pairs to evaluate against |
| Embeddings | `BAAI/bge-small-en-v1.5` (384-dim), served locally with [fastembed](https://github.com/qdrant/fastembed) | Strong retrieval quality for its size, runs on CPU, no API credits |
| Vector store | Chroma (persistent, local) | Free, runs on disk, no account needed |
| LLM | Groq `openai/gpt-oss-20b` | Free tier, fast inference |

---

## Repository structure

```
mini-RAG/
├── mini-RAGpedia.json        # Langflow flow export (no API keys)
└── HF_Model/
    └── embed_server.py       # Local Hugging Face embedding server
```

---

## Run it yourself

**Requirements:** Python 3.10+, [Langflow](https://docs.langflow.org/get-started-installation), and a free [Groq API key](https://console.groq.com/keys).

**1. Start the local embedding server**

```powershell
cd HF_Model
python -m venv .venv
.venv\Scripts\pip install fastembed
.venv\Scripts\python embed_server.py
```

The first run downloads the model (about 130 MB). Leave the window open once you see `Ready on http://localhost:8080`. You can check it at <http://localhost:8080/health>.

**2. Get the data**

Download `passages` from [rag-mini-wikipedia](https://huggingface.co/datasets/rag-datasets/rag-mini-wikipedia) and save the passage text as a `.txt` file. Keep the `test` split (the questions and answers) **out** of ingestion, because it's the evaluation set.

**3. Import the flow**

In Langflow, import `mini-RAGpedia.json`, then:
- In the **File** component, upload your passages `.txt` file.
- In **both** Chroma components, set the same **Persist Directory** (any local folder) and **Collection Name**.
- In the **Groq** component, add your API key and choose `openai/gpt-oss-20b`.

**4. Ingest, then ask**

Click ▶ on the ingestion Chroma component once. Then open the **Playground** and ask, for example:

> *Was Abraham Lincoln the sixteenth President of the United States?*

---

## Testing roadmap

The goal of this project is testing an AI feature, not only building one. Planned work:

- [ ] **Evaluation set:** a sample of question/answer pairs from the dataset's `test` split
- [ ] **pytest suite** that calls the flow through Langflow's REST API
- [ ] **DeepEval metrics:** answer correctness, faithfulness to the retrieved context, answer relevancy, and contextual precision/recall for retrieval quality
- [ ] **Negative tests:** questions the documents can't answer should get "I don't know", not a made-up answer
- [ ] **Experiments:** compare top-k values, chunk sizes, and embedding models (`bge-small` vs `bge-base`) on the same eval set
- [ ] **CI:** run the suite on GitHub Actions to catch regressions
- [ ] **Safety tests:** prompt injection and off-topic questions

Results will be added here as they're produced.

---

## Design notes

- **Same embedding model on both sides.** Vectors from different models live in different spaces, so ingestion and search must use the identical model.
- **Ingestion is separate from search.** Two Chroma components share one persisted collection, so a question costs one embedding call instead of re-embedding the whole corpus.
- **Grounded answers.** The system prompt restricts the model to the retrieved context, which is what the faithfulness tests will verify.
