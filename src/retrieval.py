"""
retrieval.py — Semantic search over your Obsidian vault

Two-stage retrieval pipeline:
  Stage 1 (bi-encoder):   Fast approximate similarity — encodes query and every doc
                          independently, then computes cosine similarity. Gets us ~20
                          candidates quickly, even across thousands of notes.

  Stage 2 (cross-encoder): Precise re-ranking — processes (query, doc) pairs *jointly*,
                            so it can catch nuanced relevance the bi-encoder misses.
                            Slow, but only runs on the ~20 candidates, not the full vault.

Why two stages?
  A cross-encoder on every note in the vault would be too slow to run interactively.
  A bi-encoder alone is fast but imprecise (it can't model query-doc interaction).
  Combining them gives you the speed of bi-encoding with the accuracy of cross-encoding.

Embedding cache (vault/.embedding_cache/):
  Bi-encoder embeddings are persisted to disk so we never re-embed a note whose
  content hasn't changed. On startup we compare each file's mtime against a saved
  manifest; only new or modified files get re-embedded. Deleted files are pruned.

  Cache files:
    .embedding_cache/embeddings.npy   — numpy array, shape (N, 384)
    .embedding_cache/manifest.json    — list of {path, mtime, row} entries

  Size: ~1.5 KB per note (384 floats × 4 bytes). 1000 notes ≈ 1.5 MB.
"""

import os
import glob
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

from sentence_transformers import SentenceTransformer, CrossEncoder
import numpy as np

# ── Token budget constants ────────────────────────────────────────────────────
# These are the hard caps per tier. context_assembler.py enforces them.
TOKEN_BUDGET = {
    "scratchpad": 300,   # Small — it's raw working memory, not polished notes
    "retrieved":  1000,  # The bulk of injected context
    "project":    600,   # Project-specific background
    "org":        400,   # Org-level shared knowledge
    "total":      2500,  # Absolute ceiling across all tiers
}

BI_ENCODER_MODEL    = "all-MiniLM-L6-v2"                     # Fast, solid general-purpose
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2" # Trained for passage re-ranking
TOP_K_CANDIDATES    = 20  # How many candidates to pass from bi-encoder → cross-encoder
TOP_K_FINAL         = 3   # Final results returned to the assembler

# Cache lives inside the vault so it travels with it (e.g. if you move or sync the vault)
CACHE_DIR_NAME      = ".embedding_cache"
EMBEDDINGS_FILENAME = "embeddings.npy"
MANIFEST_FILENAME   = "manifest.json"


@dataclass
class RetrievedNote:
    """A single vault note returned by the retrieval pipeline."""
    path:        str   # Absolute path to the .md file
    content:     str   # Full text of the note
    score:       float # Cross-encoder relevance score (higher = more relevant)
    token_count: int   # Approximate token count
    section:     str   # Which vault section (scratchpad, projects, _org, etc.)


def _estimate_tokens(text: str) -> int:
    """
    Rough token estimate: Claude tokenizes ~4 chars per token on average.
    Using integer division by 4 keeps us slightly conservative (safer than over-estimating).
    For exact counting you'd pull in tiktoken, but that's a heavy extra dependency
    for a heuristic that's accurate enough at this scale.
    """
    return max(1, len(text) // 4)


def _get_section(filepath: str, vault_root: str) -> str:
    """
    Determine which vault section a file belongs to by inspecting the first
    directory component of its path relative to the vault root.
    e.g. vault/scratchpad/notes.md → 'scratchpad'
    """
    rel = os.path.relpath(filepath, vault_root)
    parts = Path(rel).parts
    return parts[0] if parts else "root"


def load_vault_notes(vault_root: str) -> list[dict]:
    """
    Walk the entire vault directory tree and load every .md file.

    Returns a list of dicts — we use plain dicts here (not dataclasses)
    because we embed them in numpy arrays later and dicts are easier to slice.

    Skips:
      - Files that can't be decoded as UTF-8
      - Empty files (nothing to retrieve)
    """
    notes = []
    pattern = os.path.join(vault_root, "**", "*.md")

    for filepath in glob.glob(pattern, recursive=True):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read().strip()
        except (UnicodeDecodeError, IOError):
            continue  # Skip unreadable files silently

        if not content:
            continue  # Nothing to embed

        notes.append({
            "path":        filepath,
            "content":     content,
            "section":     _get_section(filepath, vault_root),
            "token_count": _estimate_tokens(content),
        })

    return notes


class VaultRetriever:
    """
    Stateful retriever with on-disk embedding cache.

    On first run: embeds all notes, saves embeddings + manifest to disk.
    On subsequent runs: loads the cache, re-embeds only changed/new files,
    prunes rows for deleted files. Unchanged notes are never re-embedded.

    Cache lives at vault/.embedding_cache/ and travels with the vault.

    Typical usage:
        retriever = VaultRetriever(vault_root="./vault")
        retriever.index()                                 # fast after first run
        results = retriever.query("how does auth work?")
    """

    def __init__(self, vault_root: str):
        self.vault_root    = vault_root
        self.bi_encoder    = None
        self.cross_encoder = None
        self.notes         = []
        self.embeddings    = None   # numpy array, shape (N, 384)
        self._loaded       = False

        # Paths for the two cache files
        cache_dir              = os.path.join(vault_root, CACHE_DIR_NAME)
        self._cache_dir        = cache_dir
        self._embeddings_path  = os.path.join(cache_dir, EMBEDDINGS_FILENAME)
        self._manifest_path    = os.path.join(cache_dir, MANIFEST_FILENAME)

    def _load_models(self):
        """
        Lazy-load both models on first use.
        Weights are downloaded once and cached by huggingface_hub locally.
        """
        print("Loading retrieval models (first run downloads weights — ~30s)...")
        self.bi_encoder    = SentenceTransformer(BI_ENCODER_MODEL)
        self.cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)
        print("Models loaded.")

    # ── Cache helpers ─────────────────────────────────────────────────────────

    def _load_cache(self) -> tuple[np.ndarray | None, list[dict]]:
        """
        Load embeddings array and manifest from disk.

        The manifest is a list of entries:
          {"path": "/abs/path/to/note.md", "mtime": 1745000000.0, "row": 0}

        `row` is the index into the embeddings array for that note.
        Returns (None, []) if no cache exists yet.
        """
        if not os.path.exists(self._embeddings_path) or not os.path.exists(self._manifest_path):
            return None, []

        try:
            embeddings = np.load(self._embeddings_path)
            with open(self._manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            return embeddings, manifest
        except (OSError, json.JSONDecodeError, ValueError):
            # Corrupt cache — treat as missing
            return None, []

    def _save_cache(self, embeddings: np.ndarray, manifest: list[dict]):
        """
        Persist the embeddings array and manifest to disk.

        Called after every index() run that produced any changes.
        We write the numpy file first; if that succeeds, write the manifest.
        If either write fails, the next startup will detect corruption and
        fall back to a full re-embed.
        """
        os.makedirs(self._cache_dir, exist_ok=True)
        np.save(self._embeddings_path, embeddings)
        with open(self._manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    def _current_mtime(self, filepath: str) -> float:
        """Return the file's last-modified timestamp, or 0.0 if it can't be read."""
        try:
            return os.path.getmtime(filepath)
        except OSError:
            return 0.0

    # ── Main index logic ──────────────────────────────────────────────────────

    def index(self):
        """
        Incrementally index the vault using the on-disk embedding cache.

        Steps:
          1. Load existing cache (embeddings array + manifest)
          2. Walk vault to get current note list with mtimes
          3. Detect three categories:
               - Unchanged: path exists in manifest with same mtime → reuse row
               - New/modified: path missing or mtime changed → re-embed
               - Deleted: path in manifest but no longer on disk → drop row
          4. Embed only the new/modified notes (the expensive step)
          5. Rebuild the array and manifest, save to disk
        """
        if not self._loaded:
            self._load_models()

        print(f"Indexing vault: {self.vault_root}")

        # ── Step 1: Load existing cache ───────────────────────────────────────
        cached_embeddings, manifest = self._load_cache()

        # Build a lookup from path → manifest entry for O(1) access
        # {"/abs/path/note.md": {"path": ..., "mtime": ..., "row": ...}}
        manifest_by_path = {entry["path"]: entry for entry in manifest}

        # ── Step 2: Walk vault for current notes ──────────────────────────────
        current_notes = load_vault_notes(self.vault_root)

        if not current_notes:
            print("Warning: no .md files found in vault.")
            self._loaded = True
            return

        # ── Step 3: Classify each current note ───────────────────────────────
        unchanged   = []  # (note_dict, cached_row_index)
        need_embed  = []  # note_dicts that require fresh embedding

        for note in current_notes:
            path    = note["path"]
            mtime   = self._current_mtime(path)
            cached  = manifest_by_path.get(path)

            if cached and cached_embeddings is not None and abs(cached["mtime"] - mtime) < 0.01:
                # File hasn't changed — reuse the cached embedding row
                unchanged.append((note, cached["row"]))
            else:
                # New file, or content changed since last index
                need_embed.append(note)

        # Deleted files: anything in manifest not in current_notes is silently
        # dropped — we simply don't include its row when rebuilding the array.
        current_paths = {n["path"] for n in current_notes}
        deleted_count = sum(1 for p in manifest_by_path if p not in current_paths)

        # ── Step 4: Embed new/modified notes ─────────────────────────────────
        if need_embed:
            print(f"  Embedding {len(need_embed)} new/modified note(s) "
                  f"(skipping {len(unchanged)} unchanged)...")
            new_texts       = [n["content"] for n in need_embed]
            new_embeddings  = self.bi_encoder.encode(
                new_texts,
                convert_to_numpy=True,
                show_progress_bar=len(need_embed) > 10,  # progress bar only if it takes a while
                normalize_embeddings=True,
            )
        else:
            print(f"  All {len(unchanged)} note(s) unchanged — loading from cache.")
            new_embeddings = np.empty((0, 384), dtype=np.float32)

        # ── Step 5: Rebuild array and manifest ───────────────────────────────
        # Assign row indices sequentially in the new array:
        #   rows 0..len(unchanged)-1   → unchanged notes (pulled from cache)
        #   rows len(unchanged)..end   → newly embedded notes
        new_manifest   = []
        rows_from_cache = []

        for i, (note, old_row) in enumerate(unchanged):
            rows_from_cache.append(cached_embeddings[old_row])
            new_manifest.append({
                "path":  note["path"],
                "mtime": self._current_mtime(note["path"]),
                "row":   i,
            })

        for j, note in enumerate(need_embed):
            new_manifest.append({
                "path":  note["path"],
                "mtime": self._current_mtime(note["path"]),
                "row":   len(unchanged) + j,
            })

        # Stack everything into one array
        parts = []
        if rows_from_cache:
            parts.append(np.stack(rows_from_cache))
        if new_embeddings.shape[0] > 0:
            parts.append(new_embeddings)

        final_embeddings = np.vstack(parts) if parts else np.empty((0, 384), dtype=np.float32)

        # Save to disk
        self._save_cache(final_embeddings, new_manifest)

        # Materialise in RAM for queries
        # Re-order self.notes to match the row order in final_embeddings
        manifest_by_path_new = {e["path"]: e["row"] for e in new_manifest}
        self.notes      = sorted(current_notes, key=lambda n: manifest_by_path_new[n["path"]])
        self.embeddings = final_embeddings
        self._loaded    = True

        # Summary line
        parts_summary = []
        if need_embed:
            parts_summary.append(f"{len(need_embed)} embedded")
        if unchanged:
            parts_summary.append(f"{len(unchanged)} from cache")
        if deleted_count:
            parts_summary.append(f"{deleted_count} deleted")
        print(f"Indexed {len(current_notes)} note(s): {', '.join(parts_summary)}.")

    def query(self, query_text: str, top_k: int = TOP_K_FINAL) -> list[RetrievedNote]:
        """
        Run the two-stage retrieval pipeline for a user query.

        Stage 1 — bi-encoder fast pass:
          Embed the query, dot-product against all note embeddings,
          take the top TOP_K_CANDIDATES by score.

        Stage 2 — cross-encoder re-ranking:
          Feed each (query, candidate) pair to the cross-encoder, which
          attends to both jointly. Re-sort by this more accurate score.

        Returns the final top_k notes sorted by relevance (highest first).
        """
        if not self._loaded or self.embeddings is None:
            self.index()

        if not self.notes:
            return []

        # ── Stage 1: Bi-encoder candidate retrieval ──────────────────────────
        query_embedding = self.bi_encoder.encode(
            query_text,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        # Dot product = cosine similarity (both vectors are L2-normalized)
        scores = np.dot(self.embeddings, query_embedding)

        # argsort ascending, reverse → descending; slice top candidates
        num_candidates = min(TOP_K_CANDIDATES, len(self.notes))
        candidate_indices = np.argsort(scores)[::-1][:num_candidates]
        candidates = [self.notes[i] for i in candidate_indices]

        # ── Stage 2: Cross-encoder re-ranking ────────────────────────────────
        # CrossEncoder.predict() scores each (query, doc) pair jointly.
        # This is the slow step — O(candidates) model forward passes.
        pairs = [(query_text, c["content"]) for c in candidates]
        rerank_scores = self.cross_encoder.predict(pairs)

        # Zip scores back onto candidates and sort by cross-encoder score
        ranked = sorted(
            zip(candidates, rerank_scores),
            key=lambda x: x[1],
            reverse=True,
        )

        # Wrap the top results in typed dataclasses for cleaner downstream code
        return [
            RetrievedNote(
                path=note["path"],
                content=note["content"],
                score=float(score),
                token_count=note["token_count"],
                section=note["section"],
            )
            for note, score in ranked[:top_k]
        ]
