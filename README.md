# RepoInfo

RepoInfo is a local Windows application for exploring public GitHub repositories. It clones a repository without executing its code, builds a versioned code-aware index, and answers session-bound questions through a compiled LangGraph workflow with validated file-and-line citations.

There is no login. Browser sessions and chat history are temporary. Repository clones, versioned indexes, and validated answer-cache entries remain on the local machine.

## Architecture

RepoInfo has two foreground processes:

- FastAPI owns repository APIs, health reporting, local services, and the compiled LangGraph applications.
- Streamlit owns the browser UI and keeps the anonymous session ID and displayed chat turns in browser session state.

The preparation graph owns clone/reclone/use-existing decisions, validation, index reuse or construction, failure cleanup, and session binding:

```text
inspect local state
-> validate requested action
-> stage and validate clone, or validate existing clone
-> promote safely
-> inspect/reuse or build the exact versioned index
-> validate ready index
-> bind the temporary session
```

The analysis graph owns all answer control flow:

```text
validate session, clean repository HEAD, and ready index
-> build conversation-sensitive cache identity
-> lookup and revalidate cached citations
-> hit: append conversation -> return
-> miss: route -> retrieve once -> selected specialist fan-out/fan-in
-> synthesize -> validate citations -> write eligible cache entry
-> append conversation -> return
```

Ordinary Python services perform bounded Git, filesystem, parsing, embedding, ChromaDB, SQLite, and Ollama operations. LangGraph owns branching, state, specialist fan-out/fan-in, failure paths, cache transitions, and final synthesis flow.

## Prerequisites

Install these manually before setup:

1. 64-bit Python 3.11. The project is verified with Python 3.11.9. Confirm with `py -3.11 --version`. Do not use a different system `python` executable to create the environment.
2. Git for Windows, available on `PATH`.
3. Microsoft Visual C++ 2015-2022 Redistributable (x64). PyTorch and native Python packages require this runtime. The setup script reports a clear error if the registry indicates it is missing; it never installs system software.
4. Ollama for Windows. Start Ollama and explicitly download the configured model:

```powershell
ollama pull qwen2.5-coder:7b
ollama list
```

RepoInfo never pulls Ollama models automatically.

## Setup

From `C:\Users\asimi\Desktop\repoInfo`:

```powershell
.\scripts\setup.ps1
.\scripts\verify.ps1
```

`setup.ps1` is safe to rerun. It creates `.venv` only when absent, verifies Python 3.11, installs CPU-only PyTorch from the official PyTorch CPU wheel index, and installs the editable project with development dependencies. It never installs Python packages globally or changes PowerShell execution policy.

If local policy prevents running scripts, use the manual equivalent without changing that policy:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pip check
```

The first repository index build loads `BAAI/bge-small-en-v1.5`. If it is not already cached, sentence-transformers downloads it from Hugging Face. This is separate from the Ollama model.

## Start RepoInfo

Open two PowerShell windows.

Backend:

```powershell
.\scripts\start-backend.ps1
```

Frontend:

```powershell
.\scripts\start-frontend.ps1
```

Both scripts invoke `.venv\Scripts\python.exe` directly and run one visible foreground service. Defaults are FastAPI on `127.0.0.1:8000` and Streamlit on `127.0.0.1:8501`. Override local settings in `.env` using [.env.example](.env.example) as a guide.

## User workflow

1. Open the Streamlit URL and enter a public HTTPS GitHub repository URL.
2. For a new repository, choose **Clone repository**. For known repositories, choose **Use existing copy** or **Reclone latest copy**.
3. Wait for discovery, chunking, embedding, and index validation to complete.
4. Ask multiple repository questions. Progress reports cache lookup, routing, retrieval, specialists, synthesis, and citation validation.
5. Use **Change repository** to clear the current binding and conversation before selecting another repository.

Refreshing the browser creates a fresh session and loses the displayed chat. It does not clear valid clones, indexes, or answer-cache entries. A first-turn question in a new session can reuse a cache entry only when repository, commit, normalized question, bounded history, models, schemas, and relevant analysis settings all match.

## Local storage and recovery

Managed data lives under `data/` by default:

```text
data/
  repositories/<storage-key>/working-tree/
  indexes/<storage-key>/<commit-sha>/chroma/
  indexes/<storage-key>/<commit-sha>/manifest.json
  metadata/repoinfo.sqlite3
  staging/
  index-staging/
```

SQLite stores repository/index metadata and eligible validated answer-cache entries. It does not store complete chat transcripts, prompts, raw model output, secrets, or absolute source paths. Connections enable foreign-key enforcement, a 10-second busy timeout, and WAL where supported.

At startup, RepoInfo performs a bounded offline reconciliation. It removes only validated abandoned managed staging paths, recovers recognized working-tree or index backups where possible, and marks interrupted or missing metadata safely incomplete/failed. It does not clone, pull, embed, generate, reset Git, or call Ollama during reconciliation.

RepoInfo expects one backend process. Conversation checkpoints, session bindings, and single-flight cache coordination are in memory and are not shared across backend workers.

## Repository cleanliness

The ready commit SHA is not enough by itself. Before repository reuse, every question, and every cache hit, RepoInfo rejects:

- modified or deleted tracked analyzable files;
- staged analyzable changes;
- relevant untracked analyzable files.

Changes inside ignored directories such as `.git`, `.venv`, `node_modules`, `build`, `dist`, `target`, and `vendor` do not invalidate readiness. Untracked files with unsupported/non-analyzable extensions are also ignored because they cannot affect the index. RepoInfo never resets, cleans, or overwrites local changes; use the UI to reclone or prepare the repository again.

## Cache and streaming safety

Only `answered` results and grounded `partial` results with at least one validated citation are cached. Failed, rejected, empty, timed-out, unexpected-error, and uncited results are not cached.

Every hit rechecks session binding, clean Git state, exact commit, ready index, evidence identity, normalized relative path, exact line range, and current file content. A stale entry is discarded and normal analysis runs.

The SSE endpoint streams allowlisted progress and heartbeats. It never streams raw model tokens, prompts, retrieved source text, exceptions, or unvalidated citations. The `completed` event contains the final answer only after filesystem-backed citation validation.

## Citations and latency

Citations identify the actual cloned relative file, 1-based line range, optional symbol, and opaque chunk ID. Validation re-reads the current file and requires the cited range to match the retrieved evidence exactly. Absolute local paths are not returned.

On CPU, an uncached 7B Ollama request commonly takes about 3-4 minutes, depending on hardware, selected specialists, and context. The first embedding-model download and first index build can take additional time. Validated cache hits should be substantially faster.

## Health

`GET /health` reports safe readiness for:

- Ollama server and configured model;
- metadata database access;
- managed data-directory writability;
- startup reconciliation;
- embedding model name/device configuration without loading or downloading BGE.

Health checks never run generation, clone a repository, or expose absolute paths.

## Troubleshooting

- **GitHub clone timeout:** confirm GitHub is reachable, Git is on `PATH`, and retry. Existing valid copies are preserved when recloning fails.
- **Hugging Face download failure:** confirm network access and retry preparation. The previous ready index remains available. Corporate proxies may require standard Hugging Face configuration.
- **Ollama unavailable:** start Ollama, run `ollama --version`, and retry `scripts\verify.ps1`.
- **Configured model missing:** run `ollama pull qwen2.5-coder:7b`, then `ollama list`.
- **Dirty repository:** RepoInfo found an analyzable local change. It will not overwrite it. Preserve the change elsewhere, then choose reclone/prepare again.
- **Stale or missing index:** use the existing copy or prepare/reclone so the exact current commit can be indexed again.
- **Port already in use:** set `API_PORT`, `BACKEND_URL`, or `FRONTEND_PORT` in `.env`, keeping the URLs consistent, then restart the foreground services.
- **Visual C++ runtime missing:** install the Microsoft Visual C++ 2015-2022 Redistributable (x64), then rerun setup.

## Development verification

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pip list --outdated
```

Tests use fake network/model dependencies unless explicitly described as live acceptance. Repository source is treated as untrusted evidence and is never executed. Prompt content cannot change system routing, citation validation, path policy, or cache isolation.

## Scope and limitations

RepoInfo is a local, anonymous, single-process application. It is not a cloud service, multi-user platform, distributed worker system, or production hosting solution. It does not persist chat history, provide authentication, execute repository code, initialize the workspace Git repository, or install system software.
