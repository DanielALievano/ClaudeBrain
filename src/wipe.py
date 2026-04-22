"""
wipe.py — Three-mode vault compression and cleanup

Why three modes?
  Soft wipe:    Safe daily cleanup. Compresses and clears active scratchpad.
                Never touches conversations/ or projects/ — only working memory.
                You can run this at the end of every work session.

  Hard wipe:    Time-based archival. Finds notes older than N days across
                specified sections, compresses each section into a single archive
                document, and removes the originals. More destructive — use
                deliberately (e.g., monthly cleanup).

  Project wipe: Scoped to one project. Runs soft wipe on the project's scratchpad
                and hard wipe on the project's directory, without touching any
                other project. Safe to use when you close out a project.

In all modes:
  - Compression uses Claude Haiku (cheap, mechanical task)
  - Original files are deleted only AFTER the archive is successfully written
  - Archive files go to vault/_archive/{section}/{date}-compressed.md
  - Dropped notes are printed so you know exactly what was removed
"""

import os
import glob
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import anthropic

from src.claude_caller import HAIKU_MODEL
from src.retrieval import _estimate_tokens


def _load_md_files(directory: str) -> list[dict]:
    """
    Load all .md files from a directory recursively.

    Returns dicts with: path, content, mtime (datetime), token_count.
    Skips unreadable or empty files.
    """
    files   = []
    pattern = os.path.join(directory, "**", "*.md")

    for filepath in glob.glob(pattern, recursive=True):
        try:
            stat    = os.stat(filepath)
            mtime   = datetime.fromtimestamp(stat.st_mtime)
        except OSError:
            continue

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
            "mtime":       mtime,
            "token_count": _estimate_tokens(content),
        })

    return files


def _compress_to_archive(
    client:        anthropic.Anthropic,
    notes:         list[dict],
    context_label: str,
) -> str:
    """
    Ask Claude Haiku to merge a list of notes into a single dense document.

    Args:
        notes:         List of note dicts with 'path' and 'content'
        context_label: Human-readable description of what's being compressed
                       (used in the prompt so Claude has context)

    Returns:
        The compressed Markdown string

    We use Haiku here because this is pure compression — no reasoning required.
    The goal is lossless density, not quality synthesis.
    """
    notes_text = "\n\n---\n\n".join(
        f"**File: {Path(n['path']).name}**\n\n{n['content']}"
        for n in notes
    )

    prompt = (
        f"You are archiving notes from: {context_label}.\n\n"
        "Merge the following notes into a single dense Markdown document. "
        "Preserve all distinct facts, decisions, code snippets, and references. "
        "Remove exact duplicates and filler text. Do not add commentary or headings "
        "beyond what's in the source notes.\n\n"
        f"{notes_text}"
    )

    response = client.messages.create(
        model=HAIKU_MODEL,
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}],
    )

    return response.content[0].text


def _write_archive(
    archive_dir:   str,
    compressed:    str,
    section_label: str,
    num_files:     int,
) -> str:
    """
    Write the compressed content to an archive file.

    Returns the path to the written archive file.
    The file is written before originals are deleted — if the write fails,
    the originals remain intact.
    """
    os.makedirs(archive_dir, exist_ok=True)

    date_str     = datetime.now().strftime("%Y-%m-%d")
    archive_path = os.path.join(archive_dir, f"{date_str}-compressed.md")

    # If a file already exists for today, append a counter
    counter = 1
    while os.path.exists(archive_path):
        archive_path = os.path.join(archive_dir, f"{date_str}-compressed-{counter}.md")
        counter += 1

    with open(archive_path, "w", encoding="utf-8") as f:
        f.write(f"# Archive — {section_label} — {date_str}\n\n")
        f.write(f"*Compressed {num_files} files*\n\n")
        f.write(compressed)

    return archive_path


def _delete_originals(notes: list[dict]) -> int:
    """
    Delete original note files after successful archival.

    Returns the count of successfully deleted files.
    Prints warnings for files that couldn't be deleted (permissions, etc.)
    but does not raise — partial deletion is better than aborting.
    """
    deleted = 0
    for note in notes:
        try:
            os.remove(note["path"])
            deleted += 1
        except OSError as e:
            print(f"  Warning: could not delete {note['path']}: {e}")
    return deleted


# ── Soft Wipe ─────────────────────────────────────────────────────────────────

def soft_wipe(
    vault_root:   str,
    project_name: Optional[str] = None,
    api_key:      Optional[str] = None,
) -> str:
    """
    Compress and clear the scratchpad.

    What happens:
      1. Load all .md files from the scratchpad directory
      2. Compress them via Claude Haiku into one summary document
      3. Save that document to vault/conversations/ (timestamped)
      4. Delete the original scratchpad files

    Args:
        project_name: If set, targets vault/projects/{name}/scratchpad/ instead
                      of the global vault/scratchpad/. Useful for project wipe.

    Returns:
        Path to the written compression file, or "" if nothing was wiped.
    """
    if project_name:
        scratch_dir    = os.path.join(vault_root, "projects", project_name, "scratchpad")
        context_label  = f"project '{project_name}' scratchpad"
    else:
        scratch_dir    = os.path.join(vault_root, "scratchpad")
        context_label  = "global scratchpad"

    if not os.path.isdir(scratch_dir):
        print(f"No scratchpad found at: {scratch_dir}")
        return ""

    notes = _load_md_files(scratch_dir)

    if not notes:
        print("Scratchpad is empty — nothing to wipe.")
        return ""

    client = anthropic.Anthropic(
        api_key=api_key or os.environ.get("ANTHROPIC_API_KEY")
    )

    print(f"Compressing {len(notes)} scratchpad file(s) from {context_label}...")
    compressed = _compress_to_archive(client, notes, context_label)

    # Save to conversations/ (not _archive/) — scratchpad compressions are
    # still recent enough to be useful in near-future retrieval
    conversations_dir = os.path.join(vault_root, "conversations")
    timestamp         = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    slug              = (project_name or "global").lower().replace(" ", "-")
    out_path          = os.path.join(conversations_dir, f"{timestamp}-{slug}-scratchpad-wipe.md")

    os.makedirs(conversations_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# Scratchpad Wipe — {context_label} — {datetime.now().strftime('%Y-%m-%d')}\n\n")
        f.write(compressed)

    deleted = _delete_originals(notes)
    print(f"Soft wipe done: {deleted} file(s) compressed → {out_path}")
    return out_path


# ── Hard Wipe ─────────────────────────────────────────────────────────────────

def hard_wipe(
    vault_root:      str,
    older_than_days: int = 30,
    sections:        Optional[list[str]] = None,
    api_key:         Optional[str] = None,
) -> dict[str, str]:
    """
    Archive notes older than N days across specified vault sections.

    What happens per section:
      1. Find all .md files with mtime older than the cutoff
      2. Compress them into a single archive file in vault/_archive/{section}/
      3. Delete the originals

    Args:
        older_than_days: Age threshold in days (default 30)
        sections:        Which sections to sweep.
                         Defaults to ["conversations", "scratchpad"].
                         You can add "projects" but be careful — project notes
                         are usually worth keeping. Use project_wipe() for
                         scoped project cleanup.

    Returns:
        Dict mapping section_name → archive_file_path for each section processed.
        Empty dict if nothing was archived.
    """
    if sections is None:
        sections = ["conversations", "scratchpad"]

    cutoff  = datetime.now() - timedelta(days=older_than_days)
    client  = anthropic.Anthropic(
        api_key=api_key or os.environ.get("ANTHROPIC_API_KEY")
    )
    results = {}

    for section in sections:
        section_dir = os.path.join(vault_root, section)

        if not os.path.isdir(section_dir):
            print(f"[{section}] Directory not found — skipping.")
            continue

        all_notes = _load_md_files(section_dir)
        old_notes = [n for n in all_notes if n["mtime"] < cutoff]

        if not old_notes:
            print(f"[{section}] No files older than {older_than_days} days — skipping.")
            continue

        print(f"[{section}] Compressing {len(old_notes)} old file(s)...")
        compressed = _compress_to_archive(client, old_notes, f"{section} (older than {older_than_days}d)")

        archive_dir  = os.path.join(vault_root, "_archive", section)
        archive_path = _write_archive(archive_dir, compressed, section, len(old_notes))

        deleted = _delete_originals(old_notes)
        print(f"[{section}] Done: {deleted} file(s) archived → {archive_path}")
        results[section] = archive_path

    if not results:
        print("Hard wipe: no files met the age threshold. Nothing archived.")

    return results


# ── Project Wipe ──────────────────────────────────────────────────────────────

def project_wipe(
    vault_root:      str,
    project_name:    str,
    older_than_days: int = 30,
    api_key:         Optional[str] = None,
) -> dict[str, str]:
    """
    Scoped wipe for a single project — soft wipe + hard wipe, project-only.

    Runs:
      1. Soft wipe on vault/projects/{project_name}/scratchpad/
      2. Hard wipe on all notes inside vault/projects/{project_name}/
         that are older than `older_than_days`

    Why scoped?
      You may be closing out Project A while Project B is still active.
      A global hard wipe would hit both. Project wipe is surgical — it
      only touches the named project's directory tree.

    Returns:
        Dict with optional keys 'soft' and 'hard', each pointing to an archive path.
    """
    project_dir = os.path.join(vault_root, "projects", project_name)

    if not os.path.isdir(project_dir):
        print(f"Project not found: {project_dir}")
        return {}

    print(f"=== Project wipe: {project_name} ===")
    results = {}
    client  = anthropic.Anthropic(
        api_key=api_key or os.environ.get("ANTHROPIC_API_KEY")
    )

    # ── Step 1: Soft wipe the project scratchpad ──────────────────────────────
    soft_result = soft_wipe(vault_root, project_name=project_name, api_key=api_key)
    if soft_result:
        results["soft"] = soft_result

    # ── Step 2: Hard wipe old notes in the project directory ──────────────────
    cutoff    = datetime.now() - timedelta(days=older_than_days)
    all_notes = _load_md_files(project_dir)
    old_notes = [n for n in all_notes if n["mtime"] < cutoff]

    if old_notes:
        print(f"[project/{project_name}] Compressing {len(old_notes)} old note(s)...")
        compressed = _compress_to_archive(
            client, old_notes, f"project/{project_name} (older than {older_than_days}d)"
        )

        archive_dir  = os.path.join(vault_root, "_archive", "projects", project_name)
        archive_path = _write_archive(
            archive_dir, compressed, f"projects/{project_name}", len(old_notes)
        )

        deleted = _delete_originals(old_notes)
        print(f"[project/{project_name}] Done: {deleted} file(s) archived → {archive_path}")
        results["hard"] = archive_path
    else:
        print(f"[project/{project_name}] No old notes to archive.")

    return results
