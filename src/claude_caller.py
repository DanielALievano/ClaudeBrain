"""
claude_caller.py — Claude API wrapper with model routing and rolling conversation window

Model routing:
  Short / factual / lookup-style queries → claude-haiku-4-5  (fast, cheap)
  Longer / multi-step / reasoning queries → claude-sonnet-4-6 (capable, worth the cost)

  The routing heuristic is intentionally simple — word count + prefix matching.
  You can tune SIMPLE_QUERY_WORD_THRESHOLD or add your own routing logic without
  touching any other module.

Rolling conversation window:
  Claude's context window is finite. If you have a long session, naively appending
  every turn eventually hits the limit or becomes expensive.

  The strategy here:
    - Keep the last MAX_FULL_TURNS turns verbatim in the message list
    - When that fills up, ask Claude (Haiku, cheaply) to compress the oldest
      SUMMARIZE_AFTER_TURNS turns into a dense summary paragraph
    - Inject that summary at the start of subsequent requests as a pseudo-turn
    - Repeat — so mid-session token cost stays roughly flat no matter how long the
      session runs

  The result: Claude always has recent turns in full detail, and a summary of
  what happened earlier. Not perfect, but practical.
"""

import os
from dataclasses import dataclass, field
from typing import Optional

import anthropic

# ── Model IDs ─────────────────────────────────────────────────────────────────
HAIKU_MODEL  = "claude-haiku-4-5-20251001"  # Fast, cheap — lookups and summaries
SONNET_MODEL = "claude-sonnet-4-6"          # Capable — deep reasoning and generation

# ── Routing thresholds ────────────────────────────────────────────────────────
# Queries with this many words or fewer are routed to Haiku.
# Tune this if you find Haiku being used too often (raise it) or too rarely (lower it).
SIMPLE_QUERY_WORD_THRESHOLD = 15

# ── Rolling window configuration ──────────────────────────────────────────────
# Maximum full turns to keep before triggering a window roll.
MAX_FULL_TURNS = 8

# When rolling, compress this many of the oldest turns into the summary.
# Keeps the most recent (MAX_FULL_TURNS - SUMMARIZE_AFTER_TURNS) turns intact.
SUMMARIZE_AFTER_TURNS = 5


@dataclass
class Turn:
    """A single completed conversation turn — one user message + one assistant reply."""
    user:      str
    assistant: str


@dataclass
class ConversationState:
    """
    Tracks conversation history for the current session.

    older_summary: A compressed paragraph summarizing turns that have been
                   rolled out of the active window. None until first roll occurs.

    active_turns:  The most recent full turns, kept verbatim for maximum fidelity.
    """
    older_summary: Optional[str]  = None
    active_turns:  list[Turn]     = field(default_factory=list)


def _is_simple_query(query: str) -> bool:
    """
    Decide whether a query is 'simple' (route to Haiku) or 'deep' (route to Sonnet).

    Heuristics:
      1. Short queries (word count ≤ threshold) → simple
      2. Queries starting with common lookup phrases → simple
         regardless of length (e.g., "list all the API endpoints we discussed")

    This runs before the API call so there's no latency cost.
    """
    words = query.strip().split()

    if len(words) <= SIMPLE_QUERY_WORD_THRESHOLD:
        return True

    # Known lookup-style prefixes that are rarely reasoning-heavy
    lookup_prefixes = (
        "what is", "what are", "who is", "who are",
        "where is", "where are", "when did", "when does",
        "define ", "list ", "show me ", "give me a list",
    )
    lowered = query.lower()
    if any(lowered.startswith(p) for p in lookup_prefixes):
        return True

    return False


def _select_model(query: str, force_model: Optional[str] = None) -> str:
    """
    Select the Claude model for this query.

    Args:
        query:       The user's input text
        force_model: If set, skip routing and use this model string directly.
                     Useful for `--model haiku` CLI flags.
    """
    if force_model:
        return force_model
    return HAIKU_MODEL if _is_simple_query(query) else SONNET_MODEL


def _build_messages(state: ConversationState, current_query: str) -> list[dict]:
    """
    Construct the messages list to send to the Claude API.

    Message layout:
      [optional summary pseudo-turn] → [active turns verbatim] → [current query]

    The summary is injected as a user/assistant pair rather than into the system
    prompt. This keeps the system prompt purely about context (vault notes) and
    makes the conversation history feel natural in the message thread.
    """
    messages = []

    # Inject compressed history summary if it exists
    if state.older_summary:
        messages.append({
            "role":    "user",
            "content": "[Session context: here is a compressed summary of earlier turns in this session]",
        })
        messages.append({
            "role":    "assistant",
            "content": f"Understood. Summary of earlier conversation:\n\n{state.older_summary}",
        })

    # Append the verbatim active turns
    for turn in state.active_turns:
        messages.append({"role": "user",      "content": turn.user})
        messages.append({"role": "assistant", "content": turn.assistant})

    # The current user query goes last
    messages.append({"role": "user", "content": current_query})

    return messages


def _summarize_old_turns(
    client:            anthropic.Anthropic,
    turns_to_compress: list[Turn],
    existing_summary:  Optional[str],
) -> str:
    """
    Ask Claude Haiku to compress old turns into a brief summary.

    We use Haiku for this — compression is a mechanical task that doesn't
    require Sonnet's reasoning depth. Keeping cost low here matters because
    this function can be called multiple times in a long session.

    If there's already an older_summary from a previous roll, we prepend it
    so the new summary is cumulative — we never lose history, just compress it.
    """
    turns_text = "\n\n".join(
        f"User: {t.user}\nAssistant: {t.assistant}"
        for t in turns_to_compress
    )

    prior_context = ""
    if existing_summary:
        prior_context = f"Prior summary (from even earlier turns):\n{existing_summary}\n\n"

    prompt = (
        f"{prior_context}"
        "Compress the following conversation turns into a single dense paragraph. "
        "Capture: decisions made, facts established, key code or patterns mentioned, "
        "and open questions. Remove filler. Be factual and concise.\n\n"
        f"Turns to compress:\n\n{turns_text}"
    )

    response = client.messages.create(
        model=HAIKU_MODEL,
        max_tokens=400,
        messages=[{"role": "user", "content": prompt}],
    )

    return response.content[0].text


class ClaudeCaller:
    """
    Stateful Claude API caller for a single interactive session.

    Handles:
      - Model routing (Haiku vs Sonnet) per query
      - Building the messages list from conversation state
      - Rolling the window when history accumulates
      - Exposing full history for write-back

    Usage:
        caller = ClaudeCaller(system_prompt="...vault context...")
        reply  = caller.chat("what auth pattern did we use?")
        reply  = caller.chat("show me the refresh token logic")  # history maintained
        history = caller.get_full_history()  # for write_back module
    """

    def __init__(self, system_prompt: str = "", api_key: Optional[str] = None):
        self.client = anthropic.Anthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY")
        )
        self.system_prompt = system_prompt
        self.state         = ConversationState()

    def chat(
        self,
        query:       str,
        force_model: Optional[str] = None,
        verbose:     bool          = False,
    ) -> str:
        """
        Send a user message, get a reply, and record the turn.

        Args:
            query:       The user's question or instruction
            force_model: Override auto-routing (pass HAIKU_MODEL or SONNET_MODEL)
            verbose:     If True, print which model was selected before each call

        Returns:
            The assistant's reply as a plain string
        """
        model = _select_model(query, force_model)

        if verbose:
            label = "Haiku (simple)" if model == HAIKU_MODEL else "Sonnet (deep)"
            print(f"  [model → {label}]")

        # Roll the window before building messages if we've hit the limit
        if len(self.state.active_turns) >= MAX_FULL_TURNS:
            self._roll_window()

        messages = _build_messages(self.state, query)

        response = self.client.messages.create(
            model=model,
            max_tokens=1024,
            system=self.system_prompt,
            messages=messages,
        )

        reply = response.content[0].text

        # Record the completed turn
        self.state.active_turns.append(Turn(user=query, assistant=reply))

        return reply

    def _roll_window(self):
        """
        Compress the oldest SUMMARIZE_AFTER_TURNS turns and trim them from
        active_turns. Called automatically by chat() when the window is full.

        After rolling:
          - older_summary holds a compressed paragraph of all rolled turns
          - active_turns contains only the turns we kept verbatim
        """
        to_compress         = self.state.active_turns[:SUMMARIZE_AFTER_TURNS]
        self.state.active_turns = self.state.active_turns[SUMMARIZE_AFTER_TURNS:]

        print("  [rolling conversation window — compressing older turns...]")

        self.state.older_summary = _summarize_old_turns(
            self.client,
            to_compress,
            self.state.older_summary,
        )

    def update_system_prompt(self, new_prompt: str):
        """
        Replace the system prompt mid-session.

        Called by the CLI after each query when the context assembler
        refreshes the retrieved notes for the new query topic.
        """
        self.system_prompt = new_prompt

    def get_full_history(self) -> dict:
        """
        Return the full conversation state as a plain dict.

        Used by write_back.py to generate the end-of-session summary.
        The dict is intentionally simple — no circular refs, easy to inspect.
        """
        return {
            "older_summary": self.state.older_summary,
            "active_turns": [
                {"user": t.user, "assistant": t.assistant}
                for t in self.state.active_turns
            ],
        }
