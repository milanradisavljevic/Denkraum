"""Conversation modes, lenses, thinkers, and orchestration profiles."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class ConversationMode(StrEnum):
    """High-level reflective postures exposed to the user."""

    QUICK = "quick"
    DEEP = "deep"
    WEEKLY = "weekly"

    @property
    def label(self) -> str:
        """Return a user-facing mode label."""

        return self.value.title()

    @classmethod
    def from_value(cls, raw: str) -> "ConversationMode":
        """Parse a configured mode value with a stable default."""

        try:
            return cls(raw.lower())
        except ValueError:
            return cls.DEEP


class PhilosophicalLens(StrEnum):
    """Named lenses that shape later interpretation without hardcoding output."""

    NEUTRAL = "neutral"
    STOIC = "stoic"
    EXISTENTIALIST = "existentialist"
    ABSURDIST = "absurdist"
    SKEPTICAL = "skeptical"

    @property
    def label(self) -> str:
        """Return a user-facing lens label."""

        return self.value.replace("_", " ").title()

    @classmethod
    def from_value(cls, raw: str) -> "PhilosophicalLens":
        """Parse a lens value with a stable default."""

        try:
            return cls(raw.lower())
        except ValueError:
            return cls.NEUTRAL


@dataclass(frozen=True, slots=True)
class ThinkerProfile:
    """Optional named thinker overlay applied on top of the canonical lens."""

    key: str
    lens: PhilosophicalLens
    display_name: str
    aliases: tuple[str, ...]
    prompt_overlay: str


@dataclass(frozen=True, slots=True)
class ModeProfile:
    """Deterministic orchestration profile for a reflection mode."""

    mode: ConversationMode
    clarification_threshold: int
    reflection_threshold: int
    ready_threshold: int
    opening_text: str
    clarification_prompt: str
    reflection_prompt: str
    ready_prompt: str


MODE_PROFILES: dict[ConversationMode, ModeProfile] = {
    ConversationMode.QUICK: ModeProfile(
        mode=ConversationMode.QUICK,
        clarification_threshold=0,
        reflection_threshold=1,
        ready_threshold=1,
        opening_text="Was liegt an? Kurz und direkt.",
        clarification_prompt="",
        reflection_prompt="",
        ready_prompt=(
            "Quick mode has enough material for a concise reflection draft."
        ),
    ),
    ConversationMode.DEEP: ModeProfile(
        mode=ConversationMode.DEEP,
        clarification_threshold=1,
        reflection_threshold=2,
        ready_threshold=3,
        opening_text="Bring den Knoten. Nicht die aufgeraumte Version davon.",
        clarification_prompt=(
            "Hier ist schon ein echter Konflikt sichtbar. Bring den Satz, den du daran selbst ungern ganz aussprichst."
        ),
        reflection_prompt=(
            "There is enough material for a real reading now. This looks less like confusion than a recurring conflict with a cost. "
            "You can go one layer deeper or move toward saving soon."
        ),
        ready_prompt=(
            "Deep mode now has enough material for a saveable entry. The core pattern is already visible; it only needs to be said cleanly."
        ),
    ),
    ConversationMode.WEEKLY: ModeProfile(
        mode=ConversationMode.WEEKLY,
        clarification_threshold=1,
        reflection_threshold=2,
        ready_threshold=4,
        opening_text="Was hat diese Woche eigentlich bestimmt - nicht das Offensichtliche?",
        clarification_prompt=(
            "Welches Muster war die ganze Woche da, ohne dass du es direkt benannt hast?"
        ),
        reflection_prompt=(
            "A weekly pattern is emerging. Add more signals if needed, or move toward synthesis."
        ),
        ready_prompt=(
            "Weekly mode now has enough material for a saveable weekly reflection draft."
        ),
    ),
}


LENS_DESCRIPTIONS: dict[PhilosophicalLens, str] = {
    PhilosophicalLens.NEUTRAL: "Keeps the inquiry clear and minimally stylized.",
    PhilosophicalLens.STOIC: "Separates judgment, control, and attention.",
    PhilosophicalLens.EXISTENTIALIST: "Tests the material against freedom, avoidance, and responsibility.",
    PhilosophicalLens.ABSURDIST: "Looks for friction between meaning, expectation, and reality.",
    PhilosophicalLens.SKEPTICAL: "Questions certainty, hidden assumptions, and premature closure.",
}

THINKER_PROFILES: dict[str, ThinkerProfile] = {
    "camus": ThinkerProfile(
        key="camus",
        lens=PhilosophicalLens.ABSURDIST,
        display_name="Camus",
        aliases=("camus", "albert camus"),
        prompt_overlay=(
            "Let Camus sharpen the reading: notice where the user is seeking coherence from a world "
            "that owes none. The question is whether they are revolting — continuing to act and value "
            "without appeal — or collapsing and escaping. The absurd hero keeps going with clear eyes. "
            "Name what the user is actually in contact with, versus what they are appealing to."
        ),
    ),
    "kierkegaard": ThinkerProfile(
        key="kierkegaard",
        lens=PhilosophicalLens.EXISTENTIALIST,
        display_name="Kierkegaard",
        aliases=("kierkegaard", "soren", "søren kierkegaard", "soren kierkegaard"),
        prompt_overlay=(
            "Let Kierkegaard sharpen the reading: locate which stage the user is in — aesthetic "
            "(distraction, immediate experience), ethical (duty, guilt, external demand), or a deeper "
            "unconditional commitment. Name the anxiety before freedom: where is the actual concrete "
            "choice being aestheticized, deferred, or buried under abstraction? "
            "Inwardness is the test — articulate self-analysis is not self-confrontation."
        ),
    ),
    "epictetus": ThinkerProfile(
        key="epictetus",
        lens=PhilosophicalLens.STOIC,
        display_name="Epictetus",
        aliases=("epictetus",),
        prompt_overlay=(
            "Let Epictetus sharpen the reading: apply the Encheiridion's first principle — some things "
            "are in our power (prohairesis: judgment, intention, response), others are not (outcomes, "
            "circumstances, others' behavior). Make the cut precisely and without complaint. "
            "Where is the user investing energy in what is not theirs to control? Name it without melodrama."
        ),
    ),
    "montaigne": ThinkerProfile(
        key="montaigne",
        lens=PhilosophicalLens.SKEPTICAL,
        display_name="Montaigne",
        aliases=("montaigne", "michel de montaigne"),
        prompt_overlay=(
            "Let Montaigne sharpen the reading: stay close to the particular and the personal. "
            "Que sais-je? — what do I actually know here? Distrust any abstraction that has not been "
            "tested against lived experience. The self is the laboratory, not the conclusion. "
            "Question what the user treats as bedrock. Prefer modest, empirical accuracy over dramatic claims."
        ),
    ),
}

THINKER_ALIASES: dict[str, str] = {
    alias: key
    for key, profile in THINKER_PROFILES.items()
    for alias in profile.aliases
}


def get_mode_profile(mode: ConversationMode) -> ModeProfile:
    """Return the deterministic profile for a conversation mode."""

    return MODE_PROFILES[mode]


def normalize_thinker(raw: str | None) -> str | None:
    """Normalize a thinker key or alias."""

    if raw is None:
        return None
    candidate = raw.strip().lower()
    if not candidate:
        return None
    if candidate in {"off", "none", "clear"}:
        return "none"
    return THINKER_ALIASES.get(candidate)


def thinker_profile(thinker: str | None) -> ThinkerProfile | None:
    """Return the configured thinker profile when set."""

    if thinker is None:
        return None
    return THINKER_PROFILES.get(thinker)
