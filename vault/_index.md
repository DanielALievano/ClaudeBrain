# Vault Index

This is your ClaudeBrain vault — a personal AI-augmented knowledge base.

## Sections

| Directory | Purpose |
|---|---|
| `_org/` | Shared org knowledge (sync from team vault, read-only) |
| `conversations/` | Auto-saved session summaries |
| `scratchpad/` | Active working notes — cleared by soft wipe |
| `projects/` | Per-project knowledge bases |
| `_archive/` | Compressed old notes (output of hard/project wipe) |

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Copy and fill in your API key
cp .env.example .env

# Initialize vault structure
python cli.py init

# Start a chat session
python cli.py chat

# Chat scoped to a project (loads vault/projects/my-project/)
python cli.py chat --project my-project

# Include org knowledge layer
python cli.py chat --org

# Search vault notes without chatting
python cli.py search "how does token refresh work"

# Compress and clear scratchpad (safe daily cleanup)
python cli.py wipe soft

# Archive notes older than 30 days
python cli.py wipe hard --days 30

# Wipe everything scoped to one project
python cli.py wipe project --project my-project
```
