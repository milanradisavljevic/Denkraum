# Denkraum / Thoughtroom

[![CI](https://github.com/milanradisavljevic/Denkraum/actions/workflows/ci.yml/badge.svg)](https://github.com/milanradisavljevic/Denkraum/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/)

Denkraum is a private Telegram-based reflective companion for one person.
It turns raw writing and voice notes into structured self-clarity through memory, philosophical lenses, and deliberate conversational pressure.

Thoughtroom is the English-facing product label.
`denkraum` is the internal Python package name.

## What Denkraum Is

- single-user by design
- local-first and privacy-first
- memory-aware
- philosophically sharp without becoming theatrical
- calm, precise, and occasionally gently uncomfortable

It is not a generic journal app, not a therapy bot, not a productivity dashboard, and not a social product.

## Product Philosophy

Denkraum is built around a simple claim:
raw writing becomes more useful when it is pressured into form.

That pressure should be:

- clear, not dramatic
- reflective, not sentimental
- useful, not flattering
- memory-aware, not merely reactive

The system tries to name what is structurally important:

- the hidden thesis beneath current writing
- recurring loops across time
- the one earlier note that matters now
- the weekly pattern the user probably would not have written themselves

## v1 Capabilities

Current v1 supports:

- a private Telegram bot using long polling
- single-user authorization by Telegram user id
- `quick`, `deep`, and `weekly` reflection modes
- philosophical lenses: `neutral`, `stoic`, `existentialist`, `absurdist`, `skeptical`
- session lifecycle management with explicit states
- SQLite as the source of truth for sessions, messages, and saved entries
- provider-agnostic LLM adapters for `mock`, `glm`, `kimi`, and `ollama`
- task-aware routing: local dialogue via Ollama, weekly synthesis via OpenAI
- structured insight parsing with graceful malformed-output recovery
- hidden thesis detection
- loop detection across saved entries
- memory recall for relevant prior notes
- weekly meta-insight composition
- Dialectical Mirror generation
- Telegram voice-message download plus optional transcription
- Markdown export of recent entries and weekly reports

## Architecture

```mermaid
graph TD
    User["Telegram User"] -->|message / voice| Bot["denkraum.bot\nTelegram Handler"]
    Bot --> Auth["Auth Check\n(allowed user ID)"]
    Auth --> SM["State Machine\n(quick / deep / weekly)"]
    SM --> Conv["Conversation Manager\n+ Prompts + Lenses"]
    Conv --> Insights["Insights Engine"]
    Insights --> HT["Hidden Thesis Detector"]
    Insights --> LD["Loop Detector"]
    Insights --> MR["Memory Recall"]
    Insights --> DM["Dialectical Mirror"]
    Insights --> IC["Insight Composer"]
    Conv --> LLM["LLM Router"]
    LLM --> Ollama["Ollama (local)"]
    LLM --> OpenAI["OpenAI"]
    LLM --> GLM["GLM / Kimi"]
    SM --> Memory["SQLite Store"]
    SM --> Export["Markdown Export"]
    Memory --> MR
```

The codebase uses a `src` layout and keeps the main boundaries explicit:

- `denkraum.app`
  CLI entrypoint, runtime bootstrap, config check
- `denkraum.config`
  environment-driven settings and runtime directories
- `denkraum.bot`
  Telegram runtime, auth, commands, handlers
- `denkraum.conversation`
  modes, prompts, state machine, session manager, response models
- `denkraum.insights`
  hidden thesis, loops, memory recall, mirror, meta-insight composition
- `denkraum.memory`
  SQLite schema, repository contract, persistence models
- `denkraum.llm`
  provider-agnostic chat adapters
- `denkraum.voice`
  transcription provider abstraction
- `denkraum.export`
  Markdown export for saved material

## Setup

### 1. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

Base runtime:

```bash
pip install -e .[dev]
```

Optional local voice transcription:

```bash
pip install -e .[dev,voice]
```

### 3. Configure environment variables

```bash
cp .env.example .env
```

Minimum required to run the bot:

- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_ALLOWED_USER_ID`

### 4. Check configuration

```bash
denkraum --check
```

### 5. Run the bot

```bash
denkraum
```

## Environment Variables

See [.env.example](./.env.example) for the full template.

Key variables:

### Core

- `DENKRAUM_ENVIRONMENT`
- `DENKRAUM_LOG_LEVEL`
- `DENKRAUM_TIMEZONE`

### Telegram

- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_ALLOWED_USER_ID`
- `TELEGRAM_REJECT_UNAUTHORIZED`
- `DENKRAUM_TELEGRAM_POLL_INTERVAL_SECONDS`

### Persistence and export

- `DENKRAUM_DATABASE_PATH`
- `DENKRAUM_EXPORT_DIR`
- `DENKRAUM_MEMORY_RECALL_LIMIT`

### Conversation defaults

- `DENKRAUM_DEFAULT_CONVERSATION_MODE`

### LLM providers

- `DENKRAUM_LLM_PROVIDER`
- `DENKRAUM_LLM_MODEL`
- `DENKRAUM_LLM_MODEL_DEEP`
- `DENKRAUM_LLM_TIMEOUT_SECONDS`
- `GLM_API_KEY`
- `GLM_BASE_URL`
- `KIMI_API_KEY`
- `KIMI_BASE_URL`
- `OLLAMA_BASE_URL`
- `OLLAMA_MODEL`

### Voice / transcription

- `DENKRAUM_TRANSCRIPTION_ENABLED`
- `DENKRAUM_TRANSCRIPTION_PROVIDER`
- `DENKRAUM_TRANSCRIPTION_MODEL`
- `DENKRAUM_VOICE_STORAGE_DIR`

## Supported LLM Providers

v1 supports:

- `mock`
  deterministic local/testing adapter
- `glm`
  OpenAI-compatible chat-completions style integration
- `kimi`
  OpenAI-compatible chat-completions style integration
- `ollama`
  local HTTP API integration

The rest of the app talks only to the common adapter interface.

Current runtime defaults:

- live conversation uses the local Ollama adapter
- weekly synthesis uses the OpenAI adapter with `DENKRAUM_LLM_MODEL_DEEP`
- `mock` remains useful for tests and local scaffolding

## Telegram Commands

- `/start`
- `/help`
- `/quick`
- `/deep`
- `/weekly`
- `/weekly_report`
- `/mirror`
- `/loops`
- `/recall`
- `/export_recent`
- `/lens`
- `/reset`
- `/save`
- `/cancel`
- `/status`

## Voice Notes

Telegram voice messages are downloaded locally first.
Then Denkraum sends the local file through the transcription provider boundary.

v1 providers:

- `noop`
  graceful fallback that clearly tells the user transcription is unavailable
- `faster_whisper`
  optional local provider when installed

Transcription stays separate from the LLM reflection layer.
Once a usable transcript exists, it is handled like normal text input.

## Exports

`/export_recent` exports recent saved entries to Markdown and sends the file back through Telegram.

Exports are designed to be:

- readable in plain text
- archival-friendly
- focused on summaries and insight sections
- not dependent on the bot runtime as the source of truth

Weekly entries include weekly-report sections when that metadata exists.

## Running Tests

Full suite:

```bash
.venv/bin/python -m pytest -q
```

Focused examples:

```bash
.venv/bin/python -m pytest -q tests/test_bot_handlers.py
.venv/bin/python -m pytest -q tests/test_memory_recall.py
.venv/bin/python -m pytest -q tests/test_transcription.py
```

## Current Limitations

v1 intentionally does not yet include:

- streaming model responses
- embeddings or semantic vector search
- multi-user support
- webhooks
- a web frontend
- rich voice-provider management beyond the simple local abstraction
- advanced migration tooling beyond the lightweight SQLite bootstrap path
- polished production deployment automation

The reflective engines are useful now, but still deliberately compact and inspectable.

## Roadmap

Likely v2 directions:

- stronger prompt iteration and model-specific tuning
- richer memory retrieval and confidence calibration
- better transcription ergonomics and provider support
- more nuanced weekly and longitudinal reporting
- export improvements beyond Markdown
- operational deployment guides and packaging hardening
