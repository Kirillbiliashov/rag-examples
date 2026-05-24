# RAG From Scratch

A collection of working examples for the techniques covered in LlamaIndex's
[Building RAG from Scratch](https://developers.llamaindex.ai/python/framework/optimizing/building_rag_from_scratch/)
guide.

The code here implements the same concepts you'll find in the official LlamaIndex
notebooks, but the codebase has been restructured into proper Python modules with
classes, abstractions, factory methods, and CLI entrypoints — closer to how you'd
actually ship these pipelines in a real project.

## Goals

- **Open-source only.** Every sample runs end-to-end with free / OSS tooling:
  [Ollama](https://ollama.com/) for the LLM (phi3),
  [HuggingFace](https://huggingface.co/) sentence-transformers for embeddings
  (`BAAI/bge-small-en`), and [Pinecone](https://www.pinecone.io/) free tier or
  in-memory / local vector stores. No paid OpenAI keys required for the active
  paths.
- **Refined structure.** Each file uses CLI args, file-level prompt constants,
  and pipeline classes with `from_*` factory methods so the setup logic is
  reusable rather than top-level script noise.
- **One concept per file.** Each script demonstrates a single technique from the
  guide and can be read top-to-bottom.

## Setup

### 1. Python virtual environment

Requires **Python 3.11+**.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> `requirements.txt` includes `llama-cpp-python`, which builds from source and
> needs a C/C++ toolchain. If you only use Ollama (the default in every sample),
> you can safely remove `llama-cpp-python` and `llama-index-llms-llama-cpp` from
> `requirements.txt` to skip that build.

### 2. Local LLM — Ollama + phi3

Every sample defaults to running [Microsoft phi3](https://ollama.com/library/phi3)
locally via Ollama. Install it once:

1. Install Ollama: https://ollama.com/download
2. Pull the model:
   ```bash
   ollama pull phi3
   ```
3. Make sure the Ollama daemon is running (`ollama serve` or the desktop app).

You can swap to a different Ollama model by editing the `Ollama(model="phi3", ...)`
call in any sample's `main()`.

### 3. Pinecone (only needed for samples that use it)

The samples that write to a hosted vector store use Pinecone. Sign up for the
free tier at https://www.pinecone.io/ and put your API key in a `.env` file at
the repo root:

```
PINECONE_API_KEY=your-key-here
```

`python-dotenv` loads it automatically.

### 4. Sample data

Most samples expect a PDF or CSV directory at a path you pass via `--file-path`.
A couple of convenient public sources:

```bash
mkdir data

# Llama 2 paper — used by router.py, fusion-retriever.py, etc.
wget --user-agent "Mozilla" "https://arxiv.org/pdf/2307.09288.pdf" -O "data/llama2.pdf"

# WikiTableQuestions — used by text-to-sql.py
wget "https://github.com/ppasupat/WikiTableQuestions/releases/download/v1.0.2/WikiTableQuestions-1.0.2-compact.zip" -O data.zip
unzip data.zip
```

---

## Files

### [data-ingestion.py](data-ingestion.py)
Manual ingestion pipeline: parses a PDF page-by-page with PyMuPDF, splits with
`SentenceSplitter`, embeds with HuggingFace, and writes to Pinecone. Then runs
the provided query through `VectorStoreIndex.from_vector_store(...)` to verify
retrieval over the freshly ingested index.

**Args:** `--file-path`, `--query`

### [retrieval.py](retrieval.py)
Custom `PineconeRetriever` (subclass of `BaseRetriever`) that embeds the query,
runs a `VectorStoreQuery` against Pinecone, and wraps results as `NodeWithScore`.
Self-contained: each run wipes the Pinecone index, ingests the provided PDF
(parse → split → embed → write), then queries. Exposes two execution paths:
`query_with_engine` (full RAG synthesis via `RetrieverQueryEngine`) and
`retrieve_nodes` (raw retrieval).

**Args:** `--file-path`, `--query`

### [vector-store.py](vector-store.py)
A from-scratch `CustomVectorStore` (subclass of `BasePydanticVectorStore`)
backed by an in-memory dict, with metadata filtering and cosine-similarity dense
search computed in NumPy. `CustomVectorStorePipeline` wraps node parsing +
querying so the same flow can be re-used over any PDF.

**Args:** `--file-path`, `--query`

### [response-synthesis.py](response-synthesis.py)
Three response synthesis strategies built behind a single abstract `QueryEngine`
interface (`query(query_str, qa_prompt) -> str`): `StuffQueryEngine` (concat all
context), `CreateRefineQueryEngine` (sequential refinement), and
`TreeSummarizeQueryEngine` (hierarchical async summarization).
`ResponseSynthesisPipeline` is a factory that builds each engine over a shared
Pinecone-backed retriever.

**Args:** `--file-path`, `--query`

### [router.py](router.py)
A `RouterQueryEngine` (subclass of LlamaIndex's `CustomQueryEngine`) that uses
the LLM to pick between a `VectorStoreIndex` (targeted lookup) and a
`SummaryIndex` (whole-document summarization), then either returns the single
chosen response or merges multiple via `TreeSummarize`. Exposes both
`custom_query` (using `structured_predict`) and `route_query` (manual JSON
parsing via a `RouterOutputParser`).

**Args:** `--file-path`, `--query`

### [fusion-retriever.py](fusion-retriever.py)
A `FusionRetriever` that generates `num_queries` LLM-expanded variants of the
input query, runs them in parallel against multiple retrievers (vector + BM25),
and fuses results via [Reciprocal Rank Fusion](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf).
`FusionRetrievalPipeline.from_pdf(...)` wires up the vector index, BM25
retriever, and `RetrieverQueryEngine` in one call.

**Args:** `--file-path`, `--query`

### [evaluation.py](evaluation.py)
Synthetic QA-pair generation + LLM-as-judge evaluation. Defines an abstract
`Evaluator` base class with two concrete implementations: `CorrectnessEvaluator`
(scores generated answer vs. reference) and `FaithfulnessEvaluator` (checks
whether the answer is supported by retrieved contexts via `Refine`). Results
are aggregated into a pandas DataFrame.

**Args:** `--file-path`, `--num-questions-per-chunk` (default 5),
`--max-nodes` (default 1, `0` = no limit)

### [text-to-sql.py](text-to-sql.py)
End-to-end text-to-SQL workflow over a directory of CSV files.
`CSVTableLoader` discovers CSVs, generates LLM table summaries (with on-disk
JSON caching), and materializes each DataFrame as a SQLAlchemy table.
`TextToSQLPipeline` builds an `ObjectIndex` over table schemas plus per-table
row indices, then drives a two-step `Workflow` that retrieves relevant tables,
generates SQL, executes it, and synthesizes a natural-language response.

**Args:** `--data-dir`, `--query`, `--db-url`, `--tableinfo-dir`,
`--table-index-dir`

### [hybrid-search.py](hybrid-search.py)
Dense + sparse hybrid retrieval using [Qdrant](https://qdrant.tech/) with
`enable_hybrid=True` and the `Qdrant/bm25` sparse model. Loads documents from
`data/`, indexes them once, and runs a sample query with
`vector_store_query_mode="hybrid"`. Requires a local Qdrant instance on
`localhost:6333` (`docker run -p 6333:6333 qdrant/qdrant`).

**Args:** none — query and document folder are hardcoded.

### [open-source-rag.py](open-source-rag.py)
Self-contained end-to-end RAG pipeline (ingest + retrieve + synthesize) using
only open-source components: HuggingFace embeddings, Ollama LLM, Pinecone
vector store, and a custom `PineconeRetriever`. Demonstrates how the pieces
from the other files fit together in a single script.

**Args:** `--file-path`, `--query`

---

## Running a sample

```bash
source .venv/bin/activate
python data-ingestion.py --file-path ./data/llama2.pdf --query "What is the safety finetuning process?"
python router.py --file-path ./data/llama2.pdf --query "Can you give a summary of this paper?"
python text-to-sql.py --data-dir ./WikiTableQuestions/csv/200-csv --query "What was the year that The Notorious BIG was signed to Bad Boy?"
```

phi3 is small and runs comfortably on a laptop CPU; expect 30s–2min per query
depending on prompt length and your hardware.
