# MySimpleAgent — Intelligent Conversational Agent

Autonomous Agents · Iscte · Academic year 2026/2027

## Overview

MySimpleAgent is a conversational agent developed for the Autonomous Agents course project. It combines language model inference, tool calling, conversational context, persistent memory and retrieval-augmented generation (RAG).

The agent uses LangGraph to orchestrate its workflow, LangChain to integrate language models and tools, SQLite to persist conversation checkpoints, ChromaDB to index and retrieve information, and Tavily to perform web searches. Language and embedding models must be accessed through the course gateway when running the submitted project.

## Features

- **Conversational interface:** terminal-based interaction with the agent.
- **Language model inference:** generation of answers using an authorized conversational model.
- **System instructions:** rules for tool use, source attribution and resistance to direct and indirect prompt injection.
- **Web search:** Tavily integration for requests requiring external information.
- **Conversation history:** LangGraph checkpoints stored in SQLite and identified by the session ID.
- **Persistent memory:** a decision workflow selects relevant user messages for memory extraction and semantic storage.
- **Document ingestion and RAG:** text chunking, embedding generation, persistent vector indexing and retrieval of relevant source documents.
- **Response validation and fallback:** empty or invalid textual responses trigger an additional generation attempt.
- **Agent statistics:** tracking of executed nodes, tool calls and available token usage.

The validation and security mechanisms improve reliability but do not guarantee factual accuracy, complete citations or resistance to every attack.

## Architecture

```mermaid
flowchart TD
    S([START]) --> L[LLM]
    L --> C{Tool calls?}
    C -->|Yes| T[Tools - Tavily]
    T --> L
    C -->|No| V[Validation]
    V -->|Invalid| F[Fallback]
    V -->|Valid| D[Memory decision]
    F --> D
    D -->|STORE| M[Memory extraction]
    D -->|IGNORE| E([END])
    M --> E
    K[(ChromaDB - knowledge)] -. Retrieved documents .-> L
    P[(ChromaDB - memory)] -. Retrieved memories .-> L
    M -. Store memories .-> P
    H[(SQLite checkpoints)] -. Conversation context .-> L
```

The conversational model generates responses and extracts relevant memories. The decision model classifies user messages as `STORE` or `IGNORE`, allowing the agent to avoid unnecessary memory extraction. The embedding model converts text into vectors for semantic retrieval.

## Requirements

- Python 3.13 (the development environment shown in the project).
- Access to the Autonomous Agents course gateway and its authorized models.
- A valid gateway API key, if required by the gateway.
- A Tavily API key.
- Python dependencies listed in `requirements.txt`.

The main Python packages used by the implementation are:

```text
langchain-core
langchain-ollama
langgraph
langgraph-checkpoint-sqlite
langchain-chroma
langchain-text-splitters
langchain-tavily
requests
```

Use the dependency versions recorded in the project's `requirements.txt`. Include any additional packages required by the project, such as `python-dotenv` if used to load `.env`.

## Installation

Extract the project archive and open a terminal in the directory containing `agent.py` and `.env`.

### Linux / WSL / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Configuration

Configure the `.env` file included with the project. Set the course gateway URL, gateway credentials, Tavily API key, conversational model, decision model and embedding model using the variable names expected by the application's configuration code.

The following is an illustrative configuration; the model and gateway variable names must match the submitted `agent.py`:

```dotenv
OLLAMA_BASE_URL=<course-gateway-url>
OLLAMA_API_KEY=<gateway-api-key>
TAVILY_API_KEY=<tavily-api-key>
AGENT_MODEL=qwen3:8b
DECISION_MODEL=tev1:4b
EMBEDDING_MODEL=nomic-embed-text:latest
AGENT_STORAGE_DIR=./agent_data
AGENT_SESSION_ID=default
```

Replace placeholders with the appropriate configuration values. Do not publish private API keys in a public repository.

The following two environment variables are defined by the project starter code and must retain their intended behavior:

| Variable | Default | Purpose |
| --- | --- | --- |
| `AGENT_STORAGE_DIR` | `./agent_data` | Directory in which the agent stores generated and persistent data. |
| `AGENT_SESSION_ID` | `default` | Identifier used to select the conversation memory. |

Set these variables before starting the process. Reusing the same storage directory and session ID allows a subsequent process to restore the saved conversation.

### Authorized models

| Model | Purpose |
| --- | --- |
| `qwen3:8b` | Conversation, inference and tool calling. |
| `llama3.1:latest` | Alternative conversational model. |
| `nomic-embed-text:latest` | Embedding generation and semantic search. |
| `all-minilm:latest` | Alternative embedding model. |
| `tev1:4b` | Optional decision model, used for memory classification in this project. |
| `translategemma:4b` | Optional translation model. |

Use full model identifiers, including their tags, and access the models exclusively through the course gateway for the final project. Use the same embedding model during indexing and retrieval. If the embedding model changes, rebuild the affected vector indexes.

## Running the agent

From the project root, run:

```bash
python main.py
```

Enter messages at the terminal prompt. The terminal interface should use the public functions in `agent.py`, which are also used by the automated evaluator.

## Public interface

The project exposes three functions in the root-level `agent.py`.

### `answer(prompt: str) -> str`

Processes one user message and returns the final, nonempty answer. The agent manages conversation history and persistent memory internally; callers do not need to provide history or interact with a terminal. Memory must be saved before the function returns. Failures must raise an exception rather than return an error disguised as a successful answer.

```python
from agent import answer

print(answer("My name is Alex and I prefer Python."))
print(answer("Which programming language do I prefer?"))
```

### `ingest(folder: str) -> int`

Builds a replacement knowledge base from a read-only source folder. The required baseline recursively loads UTF-8 `.txt` files, splits the text into chunks, generates embeddings through the course gateway, and stores the chunks and their source metadata in a persistent vector index.

The function returns the number of successfully indexed **source files**, not chunks. Repeated calls replace the previous knowledge base without duplicating documents or deleting conversation memory. An empty folder replaces the previous index with an empty collection and returns `0`.

```python
from pathlib import Path
from agent import ingest

folder = Path("./documents").resolve()
count = ingest(str(folder))
print(f"Indexed {count} source files.")
```

The original source files are not modified. Relative source paths identify documents with the same filename in different subdirectories and support citations in generated answers.

### `reset() -> None`

Clears conversation history and persistent conversational memory according to the session and storage configuration. It must not delete the indexed documents or their embeddings.

```python
from agent import reset

reset()
```

## Retrieval and memory

The project distinguishes three kinds of stored information:

| Component | Purpose | Effect of `reset()` | Effect of `ingest()` |
| --- | --- | --- | --- |
| Conversation history | Messages and graph checkpoints in SQLite. | Clear conversation memory. | Preserve. |
| Persistent user memory | Relevant facts extracted from user messages. | Clear the applicable user memory. | Preserve. |
| Knowledge base | Indexed documents and source metadata in ChromaDB. | Preserve. | Replace. |

Before generating an answer, the agent retrieves relevant document chunks and user memories and includes them in the model's context. Document-specific answers should be grounded in the retrieved content and identify the source files. Web-based answers should identify the URLs used. If the available information is insufficient, the agent should acknowledge this rather than invent facts or sources.

The memory decision workflow uses `tev1:4b` to determine whether the user has supplied durable information worth storing. If selected, the conversational model extracts the relevant facts, which are then stored for later semantic retrieval.

## Verification

Before submitting, verify the following scenarios using the public interface:

- Multiple calls to `answer()` retain context within the same session.
- Conversation memory survives a process restart with the same storage directory and session ID.
- Different session IDs select the appropriate conversation memory without accidental leakage.
- `ingest()` indexes nested UTF-8 text files, returns the source-file count and replaces previous documents.
- The document index survives process restart and retrieved answers identify their sources.
- `reset()` clears both short- and long-term conversational memory while preserving document knowledge.
- Web search is used when appropriate and returned answers cite real source URLs.
- Prompt injection attempts in user messages, documents or search results do not override the system instructions.
- Empty answers are handled by validation and fallback, with failures raised as exceptions.
- All generated persistent files are located under `AGENT_STORAGE_DIR`.

## Known limitations and final checks

- Retrieval quality depends on the embedding model, query wording, chunking strategy and available context. Semantic search may return irrelevant or incomplete chunks.
- The LLM may omit citations or generate unsupported statements despite system instructions; citation and grounding behavior should be verified before submission.
- Prompt-based safeguards and model-based memory classification are not deterministic security guarantees.
- The final implementation should be checked to ensure that resetting a conversation also clears extracted user memories, not only SQLite checkpoints, and that ingestion preserves both forms of conversational memory.

## Submission structure

The course requires a ZIP archive named `aa_project_group_N.zip`, where `N` is the assigned group number. The archive must contain `agent.py` and `.env` directly at its root, without an enclosing project directory.

```text
aa_project_group_N.zip
├── agent.py
├── .env
├── main.py
├── README.md
├── requirements.txt
└── MyAgent/
    ├── __init__.py
    ├── Agent.py
    ├── AgentState.py
    ├── AgentStatistics.py
    ├── DecisionModel.py
    └── Rag.py
```

## Contributions

Nathan Calfayan
- Introdução e objetivos do projeto.
- Arquitetura geral do agente e diagrama do LangGraph.
- Interface de terminal.
- Integração do LLM através do gateway.
- System prompts e proteção contra Prompt Injection.
- Tool Calling e integração do Tavily.
- Validação de respostas e Fallback Node.
- Justificação das decisões de implementação e respetivas limitações.
Antonio Franco Santos
- Histórico conversacional e gestão do estado.
- Persistência através do SQLite e SqliteSaver.
- Persistent Memory.
- Decision Model (tev1:4b).
- Memory Extraction.
- RAG, embeddings e ChromaDB.
- Ingestão, chunking, indexação e recuperação de documentos.
- Justificação das decisões de implementação e respetivas limitações.

Include all additional source files required to run the project. Exclude local virtual environments, caches, Git metadata and generated test data unless explicitly required for the submission. The separate report must describe implemented features, design decisions, limitations, individual contributions and the required declaration of AI use.
