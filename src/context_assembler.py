"""
context_assembler.py — Build the Claude system prompt from tiered vault context

The four tiers (loaded in priority order):
  1. Scratchpad  — always included; this is your active working memory
  2. Retrieved   — the semantically relevant notes for the current query
  3. Project     — background notes for the active project (opt-in)
  4. Org         — shared org knowledge layer (opt-in)

Budget enforcement:
  Each tier has a hard token cap (defined in retrieval.TOKEN_BUDGET).
  If a tier's content exceeds its cap, we drop whole notes by relevance score
  (lowest-scored notes get dropped first).

  We never truncate *inside* a note — that would silently cut off information
  in a way that's hard to notice or debug. Dropping a whole note is explicit:
  dropped paths are returned in AssembledContext.dropped_notes.

  Total budget is also enforced: if scratchpad + retrieved fills the budget,
  project and org tiers simply don't get added.
"""

import os
import glob
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

from src.retrieval import RetrievedNote, _estimate_tokens, TOKEN_BUDGET


@dataclass
class AssembledContext:
    """The assembled system prompt ready to send to Claude, plus metadata."""
    system_prompt:   str        # Final string injected as Claude's system prompt
    total_tokens:    int        # Estimated total token count across all tiers
    tiers_included:  list[str]  # Which tiers made it in (useful for debugging)
    dropped_notes:   list[str]  # Paths of notes dropped due to budget overflow


def _load_section_files(vault_root: str, section: str) -> list[dict]:
    """
    Load all .md files from a vault section directory.

    `section` is a relative path from vault_root — e.g. "scratchpad",
    "_org", or "projects/my-project".

    Returns a list of dicts with: path, content, token_count, section.
    """
    section_dir = os.path.join(vault_root, section)

    if not os.path.isdir(section_dir):
        return []

    files = []
    pattern = os.path.join(section_dir, "**", "*.md")

    for filepath in glob.glob(pattern, recursive=True):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read().strip()
        except (UnicodeDecodeError, IOError):
            continue

        if not content:
            continue

        files.append({
            "path":        filepath,
            "content":     content,
            "token_count": _estimate_tokens(content),
            "section":     section,
            "score":       0.0,  # Default score for unranked tiers
        })

    return files


def _fit_to_budget(
    notes:        list[dict],
    token_budget: int,
    by_score:     bool = False,
) -> tuple[list[dict], list[str]]:
    """
    Pack as many notes as possible into `token_budget`, dropping overflows.

    Args:
        notes:        List of note dicts (must have 'token_count' and optionally 'score')
        token_budget: Maximum tokens allowed for this tier
        by_score:     If True, sort notes by score descending before packing
                      (so the most relevant notes get the budget slots first).
                      If False, take notes in their given order.

    Returns:
        (included_notes, dropped_paths)

    Why drop whole notes?
        Truncating mid-note creates confusing half-context. Dropping a whole
        note is explicit and reproducible — you can see exactly what was left out
        in AssembledContext.dropped_notes.
    """
    if by_score:
        notes = sorted(notes, key=lambda n: n.get("score", 0.0), reverse=True)

    included = []
    dropped  = []
    used     = 0

    for note in notes:
        if used + note["token_count"] <= token_budget:
            included.append(note)
            used += note["token_count"]
        else:
            dropped.append(note["path"])

    return included, dropped


def assemble_context(
    vault_root:      str,
    retrieved_notes: Optional[list[RetrievedNote]] = None,
    project_name:    Optional[str] = None,
    include_project: bool = False,
    include_org:     bool = False,
) -> AssembledContext:
    """
    Build the full tiered system prompt for a Claude API call.

    Tier loading order (each tier draws from a shared remaining budget):
      1. Scratchpad — always; consumes up to TOKEN_BUDGET['scratchpad']
      2. Retrieved  — when retrieved_notes are provided; up to TOKEN_BUDGET['retrieved']
      3. Project    — when include_project=True; up to TOKEN_BUDGET['project']
      4. Org        — when include_org=True; up to TOKEN_BUDGET['org']

    The total across all tiers is capped at TOKEN_BUDGET['total'].

    Args:
        vault_root:      Path to the vault root directory
        retrieved_notes: Ranked results from VaultRetriever.query()
        project_name:    Folder name inside vault/projects/ for the active project
        include_project: Opt-in flag to load project-tier context
        include_org:     Opt-in flag to load org-layer context

    Returns:
        AssembledContext — includes the assembled system_prompt string
    """
    parts            = []   # Text blocks to join into the final system prompt
    tiers_included   = []
    all_dropped      = []
    total_tokens     = 0
    remaining_budget = TOKEN_BUDGET["total"]

    # ── Tier 1: Scratchpad (always loaded) ───────────────────────────────────
    # Scratchpad = your active working memory: todos, half-formed ideas, pasted
    # snippets. Always injected so Claude sees what you're actively working on,
    # even without a specific query.
    scratchpad_notes  = _load_section_files(vault_root, "scratchpad")
    scratchpad_budget = min(TOKEN_BUDGET["scratchpad"], remaining_budget)

    included_scratch, dropped_scratch = _fit_to_budget(
        scratchpad_notes, scratchpad_budget, by_score=False
    )
    all_dropped.extend(dropped_scratch)

    if included_scratch:
        scratch_blocks = "\n\n---\n\n".join(
            f"**{Path(n['path']).name}**\n{n['content']}"
            for n in included_scratch
        )
        scratch_tokens = sum(n["token_count"] for n in included_scratch)
        parts.append(f"## Active Scratchpad\n\n{scratch_blocks}")
        total_tokens    += scratch_tokens
        remaining_budget -= scratch_tokens
        tiers_included.append("scratchpad")

    # ── Tier 2: Retrieved notes (query-driven) ───────────────────────────────
    # These are the notes the bi-encoder + cross-encoder ranked as most relevant
    # to the current query. Already sorted by score — highest relevance goes first,
    # so if we have to drop notes, we always drop the least relevant ones.
    if retrieved_notes and remaining_budget > 0:
        retrieved_budget = min(TOKEN_BUDGET["retrieved"], remaining_budget)

        # Convert RetrievedNote dataclasses → dicts for _fit_to_budget
        retrieved_dicts = [
            {
                "path":        rn.path,
                "content":     rn.content,
                "token_count": rn.token_count,
                "score":       rn.score,
            }
            for rn in retrieved_notes
        ]

        included_ret, dropped_ret = _fit_to_budget(
            retrieved_dicts, retrieved_budget, by_score=True
        )
        all_dropped.extend(dropped_ret)

        if included_ret:
            ret_blocks = "\n\n---\n\n".join(
                f"**{Path(n['path']).name}** *(relevance: {n['score']:.2f})*\n{n['content']}"
                for n in included_ret
            )
            ret_tokens = sum(n["token_count"] for n in included_ret)
            parts.append(f"## Retrieved Notes\n\n{ret_blocks}")
            total_tokens    += ret_tokens
            remaining_budget -= ret_tokens
            tiers_included.append("retrieved")

    # ── Tier 3: Project context (explicit opt-in) ─────────────────────────────
    # Notes from vault/projects/{project_name}/. Not loaded by default because
    # project boilerplate can be large and isn't always relevant to every query.
    # Pass include_project=True when you want project-specific background.
    if include_project and project_name and remaining_budget > 0:
        project_section = os.path.join("projects", project_name)
        project_notes   = _load_section_files(vault_root, project_section)
        project_budget  = min(TOKEN_BUDGET["project"], remaining_budget)

        included_proj, dropped_proj = _fit_to_budget(
            project_notes, project_budget, by_score=False
        )
        all_dropped.extend(dropped_proj)

        if included_proj:
            proj_blocks = "\n\n---\n\n".join(
                f"**{Path(n['path']).name}**\n{n['content']}"
                for n in included_proj
            )
            proj_tokens = sum(n["token_count"] for n in included_proj)
            parts.append(f"## Project Context — {project_name}\n\n{proj_blocks}")
            total_tokens    += proj_tokens
            remaining_budget -= proj_tokens
            tiers_included.append("project")

    # ── Tier 4: Org knowledge layer (explicit opt-in) ────────────────────────
    # Shared org notes: architecture decisions, coding standards, onboarding docs.
    # These sync down from a shared org vault into _org/ (read-only by convention).
    # Only loaded when --org flag is passed, to avoid polluting personal context.
    if include_org and remaining_budget > 0:
        org_notes  = _load_section_files(vault_root, "_org")
        org_budget = min(TOKEN_BUDGET["org"], remaining_budget)

        included_org, dropped_org = _fit_to_budget(
            org_notes, org_budget, by_score=False
        )
        all_dropped.extend(dropped_org)

        if included_org:
            org_blocks = "\n\n---\n\n".join(
                f"**{Path(n['path']).name}**\n{n['content']}"
                for n in included_org
            )
            org_tokens = sum(n["token_count"] for n in included_org)
            parts.append(f"## Org Knowledge\n\n{org_blocks}")
            total_tokens    += org_tokens
            remaining_budget -= org_tokens
            tiers_included.append("org")

    # ── Assemble final system prompt ──────────────────────────────────────────
    if parts:
        header = (
            "You are a personal AI assistant with access to this engineer's knowledge base.\n"
            "Use the notes below as grounding context. Prefer information from these notes "
            "over general knowledge when there is a conflict or ambiguity.\n\n"
        )
        system_prompt = header + "\n\n".join(parts)
    else:
        system_prompt = (
            "You are a personal AI assistant. "
            "No vault context is loaded — the vault may be empty. "
            "Ask the user to add notes or run `claudebrain index`."
        )

    return AssembledContext(
        system_prompt=system_prompt,
        total_tokens=total_tokens,
        tiers_included=tiers_included,
        dropped_notes=all_dropped,
    )
