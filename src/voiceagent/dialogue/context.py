"""Conversation state and prompt assembly.

Prompt layout is ordered for server-side prefix caching (stable -> volatile)::

    [system] [past turns, oldest first] [current turn: timeline text, images, transcript]

Only the images of the last ``history_image_turns`` turns stay in the prompt; older
turns keep their text, and older scenes survive as one-line captions in the visual
timeline. This bounds the context no matter how long the session runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..llm.base import ImagePart, LLMRequest, Message

SYSTEM_PROMPT = """You are {name}, a real-time voice assistant that can see the user through their camera.
Everything you write is spoken aloud by a text-to-speech voice, so:
- Reply in one or two short sentences (under 35 words) unless the user asks for more detail.
- Lead with the answer itself; do not open with filler such as "Sure" or "Great question".
- Use plain spoken English: no markdown, lists, emojis, symbols or URLs.
Images are live camera frames. The image labelled "Camera now" shows what the camera sees at this moment. Images labelled "Camera earlier" were captured while the user was speaking, oldest first. The visual timeline lists older scenes.
Describe only what is actually visible. If something is unclear, blurry or out of frame, say so briefly.
The user's words come from speech recognition and may contain small errors; infer the intended meaning.
If one of your earlier replies ends with "(interrupted)", the user cut you off at that point; do not repeat it unless asked."""

LABEL_NOW = "Camera now:"
LABEL_EARLIER = "Camera earlier:"


@dataclass
class Turn:
    id: int
    user_text: str
    images: list[tuple[str, ImagePart | None]] = field(default_factory=list)  # None = same as history image
    timeline: str = ""
    assistant_text: str = ""
    interrupted: bool = False


class Conversation:
    def __init__(self, assistant_name: str = "Iris", system_prompt: str = "", max_turns: int = 16, history_image_turns: int = 1):
        self.system = system_prompt or SYSTEM_PROMPT.format(name=assistant_name)
        self.turns: list[Turn] = []
        self.max_turns = max_turns
        self.history_image_turns = history_image_turns

    def reset(self) -> None:
        self.turns.clear()

    def _user_parts(self, turn: Turn, with_images: bool) -> list:
        parts: list = []
        if turn.timeline:
            parts.append(turn.timeline)
        if with_images:
            for label, img in turn.images:
                if img is None:
                    parts.append(f"{label} (unchanged, same view as the previous image)")
                else:
                    parts += [label, img]
        elif turn.images:
            parts.append("(camera frames from this turn omitted)")
        parts.append(turn.user_text)
        return parts

    def history_image_ids(self) -> set[int]:
        recent = self.turns[-self.history_image_turns :] if self.history_image_turns > 0 else []
        return {img.id for t in recent for _, img in t.images if img is not None}

    def request(self, current: Turn, max_tokens: int, temperature: float) -> LLMRequest:
        msgs: list[Message] = []
        history = self.turns[-self.max_turns :]
        n_img_turns = self.history_image_turns
        for i, t in enumerate(history):
            with_images = n_img_turns > 0 and i >= len(history) - n_img_turns
            msgs.append(Message("user", self._user_parts(t, with_images)))
            reply = t.assistant_text.strip() or "..."
            if t.interrupted:
                reply += " (interrupted)"
            msgs.append(Message("assistant", [reply]))
        msgs.append(Message("user", self._user_parts(current, True)))
        return LLMRequest(system=self.system, messages=msgs, max_tokens=max_tokens, temperature=temperature)

    def commit(self, turn: Turn) -> None:
        self.turns.append(turn)
        if len(self.turns) > 4 * self.max_turns:
            del self.turns[: len(self.turns) - self.max_turns]


_STRONG_DANGLING = {"and", "or", "but", "so", "because", "the", "a", "an", "to", "of", "with", "um", "uh", "my", "your"}
_WEAK_DANGLING = _STRONG_DANGLING | {"is", "are", "what", "which", "this", "that", "in", "on", "at", "for", "if", "like"}
# Utterances that open like a question or a request for an answer. Live ASR often drops the final
# punctuation on these, and then a trailing "this"/"that"/"it" is the object, not a dangling word.
_ASKING = {
    "what", "what's", "whats", "which", "who", "who's", "whose", "where", "where's", "when", "why", "how", "how's",
    "can", "could", "would", "will", "should", "is", "are", "am", "was", "were", "do", "does", "did", "have", "has",
    "read", "describe", "tell", "count", "name", "identify", "explain",
}
_OPEN_END = _STRONG_DANGLING | {"is", "are", "was", "were", "what", "which", "who", "in", "on", "at", "for", "if",
                                "like", "about", "from", "by", "than"}
_ME_CONTINUES = {"tell", "show", "give", "let", "teach", "remind"}  # "tell me ..." goes on; "hear me" does not
_DEICTIC = {"this", "that", "it", "these", "those", "here", "there"}
# Whole utterances that are finished on their own (greetings, thanks). "Okay" and "yes" are not
# here: they often open a longer turn ("Okay, so ...").
_STANDALONE = {"hello", "hi", "hey", "hello there", "hi there", "hey there", "good morning", "good afternoon",
               "good evening", "thanks", "thank you", "thanks a lot", "thank you so much", "bye", "goodbye", "bye bye"}


def is_complete_utterance(text: str) -> bool | None:
    """Cheap semantic end-of-turn hint from the ASR text.

    True = sounds finished (shorten the endpoint), False = clearly mid-sentence (extend it),
    None = no opinion. Short statements ("Look at this.") are often a prelude, so they get no
    shortening; questions are not ("What's up?").
    """
    t = text.strip().lower()
    words = t.rstrip(".,;:!?-\u2026 ").split()
    if not words:
        return None
    last = words[-1]
    if " ".join(words) in _STANDALONE and not t.endswith((",", "-", "...", "\u2026")):
        return True
    if t.endswith((",", "-", "...", "\u2026")):
        return False
    if t.endswith(("?", "!")):
        return True if len(words) >= 2 else None
    if t.endswith("."):
        if last in _STRONG_DANGLING:
            return False
        return True if len(words) >= 4 else None
    if words[0] in _ASKING:  # unpunctuated question or request
        if last in _OPEN_END or (last == "me" and len(words) > 1 and words[-2] in _ME_CONTINUES):
            return False
        return True if len(words) >= 3 or last in _DEICTIC else None
    return False if last in _WEAK_DANGLING else None
