# ClaudeBrain

Personal AI memory system using Obsidian and Claude. Keeps a semantic knowledge base in a local Markdown vault and injects relevant context into every Claude conversation automatically.

## Architecture

```
ClaudeBrain/
├── vault/                    ← Your Obsidian-compatible vault
│   ├── _org/                 ← Shared org knowledge (read-only sync target)
│   ├── conversations/        ← Auto-saved session summaries
│   ├── scratchpad/           ← Active working notes
│   ├── projects/             ← Per-project knowledge bases
│   ├── _archive/             ← Compressed old notes
│   └── _index.md
└── src/
    ├── retrieval.py          ← Bi-encoder + cross-encoder semantic search
    ├── context_assembler.py  ← Tiered context builder with token budgets
    ├── claude_caller.py      ← Claude API wrapper + rolling conversation window
    ├── write_back.py         ← Session summary generation and vault write-back
    └── wipe.py               ← Soft / hard / project wipe modes
```

## How It Works

**Retrieval** (`src/retrieval.py`): Two-stage semantic search — a bi-encoder (all-MiniLM-L6-v2) does fast approximate matching across all vault notes, then a cross-encoder (ms-marco-MiniLM-L-6-v2) precisely re-ranks the top candidates. Returns the 3 most relevant notes per query.

**Context assembly** (`src/context_assembler.py`): Builds Claude's system prompt from four tiers — scratchpad (always), retrieved notes (per query), project context (opt-in), org layer (opt-in). Hard token caps: scratchpad 300, retrieved 1000, project 600, org 400, total 2500. Drops whole notes by relevance score when over budget.

**Claude caller** (`src/claude_caller.py`): Routes short/lookup queries to Haiku, longer reasoning queries to Sonnet. Maintains a rolling conversation window — when history fills up, compresses oldest turns via Haiku and keeps the most recent turns verbatim.

**Write-back** (`src/write_back.py`): At session end, prompts Sonnet to generate a structured summary (decisions, patterns, open questions), saves it timestamped to `conversations/`, and cross-links it to the relevant project note.

**Wipe** (`src/wipe.py`):
- `soft` — compress scratchpad → `conversations/`, delete originals
- `hard` — archive notes older than N days → `_archive/`, delete originals
- `project` — scope both modes to a single project directory

## Setup

```bash
git clone https://github.com/DanielALievano/ClaudeBrain
cd ClaudeBrain

pip install -r requirements.txt

cp .env.example .env
# edit .env and add your ANTHROPIC_API_KEY

python cli.py init
```

## Usage

```bash
# Interactive chat (uses vault/scratchpad/ as base context)
python cli.py chat

# Chat with project + org context
python cli.py chat --project auth-service --org

# Show model routing and retrieved notes
python cli.py chat --verbose

# Semantic search (no chat)
python cli.py search "how does token refresh work"

# Cleanup
python cli.py wipe soft
python cli.py wipe hard --days 30
python cli.py wipe project --project auth-service

# Re-index after adding notes
python cli.py index
```

## Token Budgets

| Tier | Budget | Loaded when |
|---|---|---|
| Scratchpad | 300 tokens | Always |
| Retrieved notes | 1000 tokens | Per query |
| Project context | 600 tokens | `--project` flag |
| Org layer | 400 tokens | `--org` flag |
| **Total** | **2500 tokens** | Hard cap |

Notes are dropped whole (never truncated mid-note) when over budget. Lowest-relevance notes are dropped first.
