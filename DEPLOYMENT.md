# Running Veritas

Veritas is a FastAPI backend (`serving/api.py`) with a React frontend. It runs on CPU and needs
no API tokens.

```bash
make api        # backend on port 8000, using the DistilRoBERTa verifier
make frontend   # UI, in a second terminal
```

Dependencies are listed in [`requirements.txt`](requirements.txt).

## Lightweight vs. advanced serving modes

The backend (`serving/api.py`, `serving/model_loader.py`) reads its
configuration from `configs/serving.yaml` (or whatever `VERITAS_CONFIG`
points to), with every field overridable via environment variables. Two
runtime modes are provided, plus a research profile for local use:

### Lightweight mode (default — `configs/serving.yaml`)

- Retrieval: `bm25_only` (no extra model downloads).
- Reranking: `none`.
- Verifier: the first checkpoint found among the DeBERTa clean checkpoint
  (`checkpoints/deberta_verifier_clean`), the DistilRoBERTa clean checkpoint
  (`checkpoints/transformer_verifier_clean`, macro-F1 0.711), and the sklearn
  TF-IDF/LogReg baseline (`checkpoints/verifier_clean`). With none present it
  uses a mock verifier. `make api` points it at the DistilRoBERTa checkpoint.
- One transformer model in memory and no extra model downloads.

### Advanced mode (`configs/serving_advanced.yaml`)

- Retrieval: `bm25_sentence_transformer_hybrid` — adds a dense retriever
  using `sentence-transformers/all-MiniLM-L6-v2` (~80MB) fused with BM25 via
  reciprocal rank fusion (results in `reports/retrieval_eval_neural_large.json`).
- Reranking: `cross_encoder` — reranks retrieved candidates with
  `cross-encoder/ms-marco-MiniLM-L-6-v2` (~120MB) (results in
  `reports/ranking_eval_cross_encoder_large.json`).
- Verifier: same auto-resolution as lightweight mode.
- Adds ~200MB of additional model downloads and extra per-request latency
  (dense embedding + cross-encoder scoring) versus lightweight mode. Use it when retrieval and ranking quality matter
  more than cold-start time and per-request latency.

### Research mode (`configs/research_grade.yaml`)

- Adds the Mac-local MLX explanation architecture fields, strict JSON output,
  and preference reranking settings for local experimentation.
- Intended for offline research runs.

To run advanced mode:

```bash
VERITAS_CONFIG=configs/serving_advanced.yaml uvicorn serving.api:app --host 0.0.0.0 --port 8000
```

or set the individual environment variables (`VERITAS_RETRIEVAL_BACKEND`,
`VERITAS_USE_NEURAL_RETRIEVAL`, `VERITAS_RERANKER_BACKEND`,
`VERITAS_USE_CROSS_ENCODER`) directly.

`/health` and `/metrics` report the active `retrieval_backend`,
`reranker_backend`, `embedding_model`, `cross_encoder_model`, `model_name`,
and `verifier_macro_f1` so the running mode can be confirmed at runtime.
