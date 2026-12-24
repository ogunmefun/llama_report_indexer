# SkySearch

**An early document-indexing and retrieval research prototype for aviation investigation reports.**

SkySearch explores how locally stored NTSB accident reports can be indexed, searched, inspected, and queried from a Python command-line interface. The repository preserves the standalone indexing experiment; it is not a packaged production application or an operational aviation safety system.

## Engineering approach

- **Document ingestion:** LlamaIndex document loading and overlapping text chunks.
- **Semantic retrieval:** local sentence-transformer embeddings and a persistent vector index, with configurable top-k retrieval and a similarity cutoff.
- **Query backends:** MockLLM for pipeline testing, plus optional OpenAI and Ollama integrations in the source.
- **Corpus management:** file discovery, statistics, fingerprint-based change tracking, duplicate checks, and file-health inspection.
- **Targeted analysis:** single-file and filtered retrieval, PDF keyword extraction, and an experimental NTSB cause-category keyword tally.

The main implementation is [`indexer_with_llama_v3.py`](indexer_with_llama_v3.py).

## Quick start

This historical prototype requires local configuration and is not currently distributed with pinned dependencies, sample reports, or a verified installation environment.

```bash
git clone https://github.com/ogunmefun/llama_report_indexer.git
cd llama_report_indexer
python -m venv .venv
```

Activate the virtual environment (PowerShell: `.\.venv\Scripts\Activate.ps1`; macOS/Linux: `source .venv/bin/activate`).

The source imports LlamaIndex, its Hugging Face embedding integration, and document readers. A starting installation for PDF experiments is:

```bash
pip install llama-index llama-index-embeddings-huggingface pymupdf pdfminer.six
```

For optional OpenAI or Ollama backends, install the corresponding `llama-index-llms-openai` or `llama-index-llms-ollama` package and configure the service separately. OpenAI additionally requires an API key in the environment; never put keys in source control. Ollama requires an available local service and model. Other document formats may require additional reader dependencies.

Edit the `DATA_DIR` and `PERSIST_DIR` constants at the top of the script. Use a folder of authorized reports for the data directory and a separate, dedicated directory for the generated index. The embedding model may download on first use.

### Example commands

```bash
python indexer_with_llama_v3.py --help
python indexer_with_llama_v3.py --list
python indexer_with_llama_v3.py --stats
python indexer_with_llama_v3.py --llm mock --query "What evidence is discussed in these reports?" --pretty
python indexer_with_llama_v3.py --llm mock --ntsb-top-causes 5
```

These commands reflect the flags implemented in the source, not a freshly tested runtime. MockLLM is useful for exercising the retrieval pipeline; it does not generate reliable substantive answers. The cause tally is a heuristic keyword score, not a validated statistical analysis or authoritative accident-cause ranking.

## Status and limitations

- The repository contains the CLI prototype, not a working FastAPI application or web interface. The experimental API helper is unfinished.
- Paths and dependency versions require local setup; persistent-index compatibility and refresh behavior require further testing.
- `--rebuild` removes the configured persisted-index directory before rebuilding. Use it only with a dedicated, disposable index directory.
- Retrieval results and generated summaries need review against the original reports. No formal accuracy, latency, or production-readiness claims are made here.

## Related research

[ZEUS](https://github.com/ogunmefun/ZEUS-UARC-project) presents a separate, broader aviation safety research prototype and its research handoff.
