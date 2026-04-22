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
"""

import os
import glob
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
    Stateful retriever that caches models and embeddings in memory so that
    repeated queries within a session don't reload everything from disk.

    Typical usage:
        retriever = VaultRetriever(vault_root="./vault")
        retriever.index()                            # load + embed all notes
        results = retriever.query("how does auth work?")  # fast on second call
    """

    def __init__(self, vault_root: str):
        self.vault_root   = vault_root
        self.bi_encoder   = None
        self.cross_encoder = None
        self.notes        = []
        self.embeddings   = None   # numpy array, shape (num_notes, embedding_dim)
        self._loaded      = False

    def _load_models(self):
        """
        Lazy-load both models on first use.
        sentence-transformers downloads weights on first run (~80-200 MB).
        Subsequent runs use the local cache (~/.cache/huggingface/).
        """
        print("Loading retrieval models (first run downloads weights — ~30s)...")
        self.bi_encoder    = SentenceTransformer(BI_ENCODER_MODEL)
        self.cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)
        print("Models loaded.")

    def index(self):
        """
        Index the vault: load all notes and compute bi-encoder embeddings.

        Call this once at startup, or again after you've added new notes to the vault.
        Embeddings are held in RAM — they're small enough (~1 KB per note) that
        this isn't a problem unless your vault is tens of thousands of notes.
        """
        if not self._loaded:
            self._load_models()

        print(f"Indexing vault: {self.vault_root}")
        self.notes = load_vault_notes(self.vault_root)

        if not self.notes:
            print("Warning: no .md files found in vault. Add notes and run `index` again.")
            return

        texts = [n["content"] for n in self.notes]

        # encode() produces normalized embeddings → cosine similarity = dot product
        # normalize_embeddings=True is important: it allows us to use np.dot()
        # for similarity instead of a more expensive cosine formula.
        self.embeddings = self.bi_encoder.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True,
            normalize_embeddings=True,
        )

        self._loaded = True
        print(f"Indexed {len(self.notes)} notes.")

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
