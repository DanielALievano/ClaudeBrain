"""
cli.py — ClaudeBrain command-line interface

Entry point for all ClaudeBrain commands. Each command delegates to the
appropriate module in src/ — this file is purely routing and argument parsing.

Commands:
  init          Create the vault directory structure
  chat          Start an interactive chat session with vault context
  search        Semantic search over vault notes (no chat)
  wipe soft     Compress and clear the scratchpad
  wipe hard     Archive notes older than N days
  wipe project  Scoped wipe for a single project
  index         Re-index vault embeddings (run after adding new notes)

Usage examples:
  python cli.py init
  python cli.py chat --project auth-service --org
  python cli.py search "how does token refresh work"
  python cli.py wipe soft
  python cli.py wipe hard --days 14
  python cli.py wipe project --project auth-service
  python cli.py index
"""

import os
import sys
import argparse
from pathlib import Path
from dotenv import load_dotenv

# Load .env so ANTHROPIC_API_KEY can be set there instead of in the shell
load_dotenv()

# Default vault location — adjacent to this script.
# Override per-call with --vault, or set CLAUDEBRAIN_VAULT in your shell / .env.
DEFAULT_VAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vault")


def resolve_vault(args) -> str:
    """
    Determine the vault path from CLI arg → env var → default, in that order.
    Exits with an error if the resolved path doesn't exist.
    (Exception: `init` creates it, so that command bypasses this check.)
    """
    vault = getattr(args, "vault", None) or os.environ.get("CLAUDEBRAIN_VAULT", DEFAULT_VAULT)
    if not os.path.isdir(vault):
        print(f"Error: vault not found at '{vault}'")
        print("Run `python cli.py init` to create the vault, or pass --vault <path>.")
        sys.exit(1)
    return vault


# ── Commands ──────────────────────────────────────────────────────────────────

def cmd_init(args):
    """
    Create the vault directory structure.

    Creates all required top-level directories and seeds them with .gitkeep
    so they're tracked in git even when empty. Also creates vault/_index.md
    with a brief orientation note.
    """
    vault = getattr(args, "vault", None) or os.environ.get("CLAUDEBRAIN_VAULT", DEFAULT_VAULT)

    dirs = [
        os.path.join(vault, "_org"),
        os.path.join(vault, "conversations"),
        os.path.join(vault, "scratchpad"),
        os.path.join(vault, "projects"),
        os.path.join(vault, "_archive"),
    ]

    for d in dirs:
        os.makedirs(d, exist_ok=True)
        gitkeep = os.path.join(d, ".gitkeep")
        if not os.path.exists(gitkeep):
            open(gitkeep, "w").close()

    index_path = os.path.join(vault, "_index.md")
    if not os.path.exists(index_path):
        with open(index_path, "w", encoding="utf-8") as f:
            f.write("# Vault Index\n\n")
            f.write("This is your ClaudeBrain vault — a personal AI-augmented knowledge base.\n\n")
            f.write("## Sections\n\n")
            f.write("| Directory | Purpose |\n")
            f.write("|---|---|\n")
            f.write("| `_org/` | Shared org knowledge (sync from team vault) |\n")
            f.write("| `conversations/` | Auto-saved session summaries |\n")
            f.write("| `scratchpad/` | Active working notes — cleared by soft wipe |\n")
            f.write("| `projects/` | Per-project knowledge bases |\n")
            f.write("| `_archive/` | Compressed old notes (output of hard/project wipe) |\n\n")
            f.write("## Quick Start\n\n")
            f.write("```bash\n")
            f.write("# Start a chat session\n")
            f.write("python cli.py chat\n\n")
            f.write("# Chat with project context\n")
            f.write("python cli.py chat --project my-project\n\n")
            f.write("# Search notes\n")
            f.write("python cli.py search \"your query here\"\n")
            f.write("```\n")

    print(f"Vault initialized at: {vault}")


def cmd_chat(args):
    """
    Start an interactive chat session.

    On each user message:
      1. Retrieve semantically relevant notes from the vault
      2. Reassemble the system prompt with those notes injected
      3. Send the message to Claude (auto-routed Haiku/Sonnet)
      4. Print the reply and record the turn

    At session end (exit, Ctrl+C, or end-of-input), auto-saves a session summary.
    Type `save` mid-session to save without ending the session.
    """
    # Import here so startup is fast if user just runs --help
    from src.retrieval import VaultRetriever
    from src.context_assembler import assemble_context
    from src.claude_caller import ClaudeCaller
    from src.write_back import write_back_session

    vault          = resolve_vault(args)
    project        = getattr(args, "project", None)
    include_org    = getattr(args, "org", False)
    verbose        = getattr(args, "verbose", False)

    # Build the index (loads models + embeds all notes)
    retriever = VaultRetriever(vault)
    retriever.index()

    # Initial context: scratchpad only (no query yet)
    context = assemble_context(
        vault_root=vault,
        include_project=bool(project),
        project_name=project,
        include_org=include_org,
    )

    if verbose or context.dropped_notes:
        print(f"Context tiers loaded: {context.tiers_included}")
        if context.dropped_notes:
            print(f"  Dropped (over budget): {len(context.dropped_notes)} note(s)")

    caller = ClaudeCaller(system_prompt=context.system_prompt)

    project_label = f" [{project}]" if project else ""
    print(f"\nClaudeBrain ready{project_label}.")
    print("Commands: 'save' to write-back, 'exit' to end session, '\\help' for help.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession interrupted.")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit", "q"):
            break

        if user_input.lower() == "save":
            # Mid-session write-back — doesn't end the session
            history = caller.get_full_history()
            write_back_session(vault, history, project_name=project)
            continue

        if user_input.lower() == r"\help":
            print("  save     → write session summary to vault now")
            print("  exit     → save and end session")
            print("  (anything else) → sent to Claude")
            continue

        # Retrieve relevant notes for this specific query
        retrieved = retriever.query(user_input)

        if verbose and retrieved:
            for r in retrieved:
                rel = os.path.relpath(r.path, vault)
                print(f"  [retrieved] {rel} (score: {r.score:.3f})")

        # Reassemble context with the retrieved notes baked in
        context = assemble_context(
            vault_root=vault,
            retrieved_notes=retrieved,
            include_project=bool(project),
            project_name=project,
            include_org=include_org,
        )
        caller.update_system_prompt(context.system_prompt)

        reply = caller.chat(user_input, verbose=verbose)
        print(f"\nClaude: {reply}\n")

    # Auto-save on exit
    history = caller.get_full_history()
    if history["active_turns"] or history["older_summary"]:
        print("\nSaving session summary...")
        write_back_session(vault, history, project_name=project)
    else:
        print("\nNo conversation to save.")


def cmd_search(args):
    """
    Run a semantic search over vault notes and print the top results.

    Useful for testing retrieval quality or finding notes without starting
    a full chat session.
    """
    from src.retrieval import VaultRetriever

    vault     = resolve_vault(args)
    retriever = VaultRetriever(vault)
    retriever.index()

    results = retriever.query(args.query)

    if not results:
        print("No results found.")
        return

    print(f"\nTop {len(results)} results for: \"{args.query}\"\n")
    for i, note in enumerate(results, 1):
        rel_path = os.path.relpath(note.path, vault)
        print(f"[{i}] {rel_path}")
        print(f"     Score: {note.score:.4f} | ~{note.token_count} tokens")
        # Preview: first 200 chars, single line
        preview = note.content[:200].replace("\n", " ")
        print(f"     {preview}{'...' if len(note.content) > 200 else ''}")
        print()


def cmd_wipe(args):
    """Route to the correct wipe function based on the mode argument."""
    from src.wipe import soft_wipe, hard_wipe, project_wipe

    vault = resolve_vault(args)
    mode  = args.mode

    if mode == "soft":
        soft_wipe(vault, project_name=getattr(args, "project", None))

    elif mode == "hard":
        days = getattr(args, "days", 30)
        hard_wipe(vault, older_than_days=days)

    elif mode == "project":
        if not getattr(args, "project", None):
            print("Error: --project <name> is required for project wipe.")
            sys.exit(1)
        days = getattr(args, "days", 30)
        project_wipe(vault, args.project, older_than_days=days)

    else:
        print(f"Unknown wipe mode: {mode}")
        sys.exit(1)


def cmd_index(args):
    """Re-index vault embeddings. Run this after adding new notes."""
    from src.retrieval import VaultRetriever

    vault     = resolve_vault(args)
    retriever = VaultRetriever(vault)
    retriever.index()
    print("Vault indexed successfully.")


# ── Argument parser ───────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="claudebrain",
        description="ClaudeBrain — Personal AI memory system powered by Claude + Obsidian",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python cli.py init\n"
            "  python cli.py chat --project auth-service\n"
            "  python cli.py search \"how does token refresh work\"\n"
            "  python cli.py wipe soft\n"
            "  python cli.py wipe hard --days 14\n"
            "  python cli.py wipe project --project auth-service\n"
        ),
    )

    # Global flags
    parser.add_argument(
        "--vault",
        metavar="PATH",
        help="Path to vault directory (default: ./vault, or CLAUDEBRAIN_VAULT env var)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show model routing decisions and retrieved note scores",
    )

    subparsers = parser.add_subparsers(dest="command", required=True, metavar="command")

    # init
    subparsers.add_parser(
        "init",
        help="Create vault directory structure",
    )

    # chat
    chat_p = subparsers.add_parser(
        "chat",
        help="Start an interactive chat session with vault context",
    )
    chat_p.add_argument(
        "--project", "-p",
        metavar="NAME",
        help="Active project name — loads vault/projects/<name>/ context",
    )
    chat_p.add_argument(
        "--org",
        action="store_true",
        help="Include the org knowledge layer (_org/) in context",
    )

    # search
    search_p = subparsers.add_parser(
        "search",
        help="Semantic search over vault notes (no chat)",
    )
    search_p.add_argument(
        "query",
        help="Search query string",
    )

    # wipe
    wipe_p = subparsers.add_parser(
        "wipe",
        help="Compress and remove vault content",
    )
    wipe_p.add_argument(
        "mode",
        choices=["soft", "hard", "project"],
        help=(
            "soft: compress + clear scratchpad | "
            "hard: archive notes older than --days | "
            "project: scoped wipe for one project"
        ),
    )
    wipe_p.add_argument(
        "--project", "-p",
        metavar="NAME",
        help="Project name (required for 'project' mode, optional for 'soft')",
    )
    wipe_p.add_argument(
        "--days",
        type=int,
        default=30,
        metavar="N",
        help="Age threshold in days for hard/project wipe (default: 30)",
    )

    # index
    subparsers.add_parser(
        "index",
        help="Re-index vault embeddings (run after adding new notes)",
    )

    return parser


def main():
    parser = build_parser()
    args   = parser.parse_args()

    dispatch = {
        "init":   cmd_init,
        "chat":   cmd_chat,
        "search": cmd_search,
        "wipe":   cmd_wipe,
        "index":  cmd_index,
    }

    handler = dispatch.get(args.command)
    if handler:
        handler(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
