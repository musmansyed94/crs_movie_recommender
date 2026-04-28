# Movie CRS Framework

This project is a modular conversational recommender system for the Movie subset of the LLM-Redial dataset.

It supports multiple LLM-based recommendation strategies, serves them through FastAPI, includes streaming responses, supports user/session memory, logs system activity, and provides offline evaluation plus a feedback loop for improving ranking weights over time.

## What This Project Includes

- Movie dataset preprocessing
- Hybrid retrieval with dense + sparse search
- Persisted retrieval indexes
- Three CRS modes:
  - `rag`
  - `few_shot`
  - `multi_agent`
- FastAPI inference API
- Streaming endpoint
- Session memory
- Dataset-based user personalization
- Feedback collection endpoint
- Offline scoring-weight optimization
- Langfuse integration
- Logging
- Evaluation scripts
- Docker support
- Automated checks

## What is required on a new machine:

- Python 3.10+
- the dataset files
- dependencies from `requirements.txt`
- optional environment variables for OpenAI, Redis, or Langfuse


## Project Structure

```text
app/
  api/
  data/
  evaluation/
  jobs/
  llm/
  observability/
  preprocessing/
  retrieval/
  services/
data/
  raw/
  processed/
  index/
README.md
REPORT_TEMPLATE.md
PROMPT_CHANGES.md
requirements.txt
Dockerfile
docker-compose.yml
```

## Supported CRS Modes

### 1. `rag`

Retrieval-Augmented Generation mode:

- extracts preferences from the conversation
- retrieves candidate movies
- ranks candidates using current intent, retrieval relevance, and personalization
- asks the LLM to recommend only from the retrieved candidates

Best for:

- grounded recommendations
- lower hallucination risk
- retrieval-focused evaluation

### 2. `few_shot`

Few-shot mode:

- uses in-context prompt examples
- gives the LLM examples of user preference summaries and final recommendations
- generates a recommendation in the same style for the current user request

Best for:

- demonstrating prompt-based recommendation
- lightweight prompt-driven recommendation baselines

### 3. `multi_agent`

Multi-agent mode:

- `Preference Analyst Agent`
- `Candidate Selection Agent`
- `Final Recommendation Agent`

Best for:

- richer conversational reasoning
- stronger perceived personalization
- demonstrating advanced LLM system design

## Ranking Policy

The system ranks with this policy:

1. Current intent
2. Retrieved relevance
3. User history personalization

This means the latest user request is the strongest signal, retrieval is the second strongest signal, and long-term history only adjusts the ranking rather than dominating it.

## Prompt Changes That Improve Accuracy

### 1. Preference grounding before recommendation

The model first works from a structured preference summary:

- liked titles
- disliked titles
- preferred genres
- tone
- hard constraints

Why this helps:

- reduces drift
- improves use of history
- makes personalization more consistent

### 2. Candidate-constrained recommendation

The model is instructed to recommend only from the retrieved candidate set.

Why this helps:

- reduces hallucinated movie titles
- keeps the final answer grounded in retrieval evidence
- improves factual consistency

More detail:

- `PROMPT_CHANGES.md`

## Dataset Placement

By default, raw dataset files should be placed here:

```text
data/raw/
  conversation.txt
  final_data.jsonl
  item_map.json
  user_ids.json
```

You may also store the dataset somewhere else and pass the location through:

- `--raw-dir`
- or `RAW_DATA_DIR`

## Environment Variables

Optional environment variables:

```text
RAW_DATA_DIR=data/raw
OPENAI_API_KEY=your_key
OPENAI_MODEL=gpt-4o-mini
SESSION_BACKEND=memory
REDIS_URL=redis://localhost:6379/0
LOG_LEVEL=INFO
LOG_FILE_PATH=logs/app.log
LANGFUSE_ENABLED=false
```

## Fresh-Machine Setup Guide

### Step 1. Clone or copy the repo

Open a terminal in the project root.

### Step 2. Create a virtual environment

PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

### Step 3. Install dependencies

```powershell
pip install -r requirements.txt
```

If you get an error like:

```text
ModuleNotFoundError: No module named 'pydantic'
```

it means the dependencies were not installed in the active Python environment yet.

Run:

```powershell
pip install -r requirements.txt
```

and make sure your virtual environment is activated first.

### Step 4. Create the raw dataset folder

```powershell
New-Item -ItemType Directory -Force data\raw
```

### Step 5. Copy the dataset files into `data/raw`

Expected files:

- `data\raw\conversation.txt`
- `data\raw\final_data.jsonl`
- `data\raw\item_map.json`
- `data\raw\user_ids.json`

### Step 6. Run preprocessing

```powershell
python -m app.preprocessing.build_artifacts --raw-dir data/raw --output-dir data/processed
```

### Step 7. Build retrieval indexes

```powershell
python -m app.jobs.rebuild_index
```

### Step 8. Start the API

```powershell
python -m uvicorn app.api.main:app --reload
```

### Step 9. Verify health

```powershell
curl http://127.0.0.1:8000/health
```

Expected response:

```json
{"status":"ok"}
```

## Detailed Feature Guide

### Preprocessing

Command:

```powershell
python -m app.preprocessing.build_artifacts --raw-dir data/raw --output-dir data/processed
```

Outputs:

- `data/processed/movies.jsonl`
- `data/processed/conversations.jsonl`
- `data/processed/users.jsonl`
- `data/processed/retrieval_documents.jsonl`
- `data/processed/evaluation_dataset.jsonl`
- `data/processed/manifest.json`

It enriches movie data with:

- popularity
- positive mentions
- negative mentions
- related titles
- collaborative recommendation signals from liked titles
- collaborative avoidance signals from disliked titles
- inferred lexical hints

After any preprocessing or ranking changes, rerun both:

```powershell
python -m app.preprocessing.build_artifacts --raw-dir data/raw --output-dir data/processed
python -m app.jobs.rebuild_index
```

### Retrieval

Command:

```powershell
python -m app.jobs.rebuild_index
```

Outputs:

- `data/index/dense.faiss`
- `data/index/sparse_vectorizer.pkl`
- `data/index/sparse_matrix.npy`
- `data/index/manifest.json`

The retriever combines:

- dense semantic search
- sparse lexical search

### API Endpoints

#### `GET /health`

Health check endpoint.

#### `POST /recommend`

Returns a full recommendation response as JSON.

Request body fields:

- `message` required
- `history` optional
- `user_id` optional
- `top_k` optional
- `reset_session` optional
- `mode` optional

Modes:

- `rag`
- `few_shot`
- `multi_agent`

#### `POST /recommend/stream`

Streams the recommendation response.

Use this for chat-style frontends.

#### `POST /feedback`

Stores user feedback for offline ranking-weight optimization.

Example:

```powershell
curl -X POST "http://127.0.0.1:8000/recommend" -H "Content-Type: application/json" -d "{\"message\":\"Recommend me a dark fantasy movie\",\"mode\":\"rag\"}"
```



### Memory Behavior

#### If `user_id` is provided

The system loads long-term dataset-based user history automatically.

#### If `user_id` is missing

The system uses session memory.

Rules:

- omit `history` to reuse stored session history
- send `"history":[]` to ignore stored session history for that request
- send `"reset_session": true` to clear the session first

### Feedback Loop

The framework follows this improvement pattern:

1. keep the LLM fixed
2. collect feedback via API
3. optimize scoring weights offline
4. restart the API to load the improved scorer config

Optimize weights:

```powershell
python -m app.jobs.optimize_weights
```

Output:

- `data/config/scorer_weights.json`

### Evaluation

Run evaluation:

```powershell
python -m app.evaluation.run
```

For a faster quick-run evaluation on a new machine, evaluate only a subset:

```powershell
python -m app.evaluation.run --limit 100
```

You can increase the sample size as needed, for example:

```powershell
python -m app.evaluation.run --limit 500
```

Current metrics:

- `hit_rate@1`
- `hit_rate@3`
- `hit_rate@5`
- `hit_rate@10`
- `recall@1`
- `recall@3`
- `recall@5`
- `recall@10`
- `mrr`

The evaluation now scores the recommendation ranking pipeline, not just raw retrieval, so the output better reflects end-to-end recommendation quality.

For a stronger report, use:

- `REPORT_TEMPLATE.md`

### Error Analysis

The project also includes an offline error-analysis utility for inspecting recommendation misses in detail.

Why it is included:

- metrics alone do not explain why a recommendation was missed
- it helps diagnose whether failures come from retrieval, ranking, weak metadata, or noisy collaborative signals
- it provides concrete qualitative examples for the final report
- it makes iterative tuning faster and more defensible

For targeted debugging of misses, run:

```powershell
python -m app.evaluation.error_analysis --limit 100 --misses 10 --top-k 5
```

This prints:

- the evaluation query
- expected movie titles
- liked and disliked seed titles
- top predicted movies
- ranking signals for each predicted movie

### Logging

The framework logs:

- preprocessing progress
- retrieval index loading/building
- request lifecycle
- recommendation lifecycle
- feedback storage
- evaluation progress
- scoring-weight optimization progress

By default logs go to:

- console
- `logs/app.log`

Preprocessing also logs to:

- `logs/preprocessing.log`

### Langfuse

Optional Langfuse support is included for tracing:

- recommendation request
- candidate retrieval
- LLM generation
- multi-agent orchestration

Enable with environment variables if desired.

### Docker

Build locally:

```powershell
docker build -t movie-crs-rag .
docker run -p 8000:8000 movie-crs-rag
```

Run with Redis:

```powershell
docker compose up --build
```

## Example API Calls

### RAG mode

```powershell
curl -X POST "http://127.0.0.1:8000/recommend" -H "Content-Type: application/json" -d "{\"message\":\"Recommend me a dark fantasy movie\",\"mode\":\"rag\"}"
```

### Few-shot mode

```powershell
curl -X POST "http://127.0.0.1:8000/recommend" -H "Content-Type: application/json" -d "{\"message\":\"Recommend a polished classic movie similar to White Christmas\",\"mode\":\"few_shot\"}"
```

### Multi-agent mode

```powershell
curl -X POST "http://127.0.0.1:8000/recommend" -H "Content-Type: application/json" -d "{\"message\":\"Recommend a darker fantasy movie with strong characters\",\"mode\":\"multi_agent\"}"
```

### Streaming

```powershell
curl -N -X POST "http://127.0.0.1:8000/recommend/stream" -H "Content-Type: application/json" -d "{\"message\":\"Recommend me a dark fantasy movie\",\"mode\":\"rag\"}"
```

## Automated Checks

Run:

```powershell
python -m pytest -q
```

## Common Troubleshooting

### `ModuleNotFoundError: No module named 'pydantic'`

Cause:

- dependencies are not installed in the active environment

Fix:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### `ModuleNotFoundError` for another package

Cause:

- the wrong Python interpreter is being used

Fix:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Corrupted retrieval index

Cause:

- partial write in `data/index`

Fix:

```powershell
python -m app.jobs.rebuild_index
```
