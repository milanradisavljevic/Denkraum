"""Command registry and localized Telegram copy."""

from __future__ import annotations

from dataclasses import dataclass

from denkraum.conversation.modes import (
    ConversationMode,
    LENS_DESCRIPTIONS,
    PhilosophicalLens,
    THINKER_PROFILES,
    normalize_thinker,
)
from denkraum.language import SupportedLanguage


@dataclass(frozen=True, slots=True)
class CommandDefinition:
    """Description of a Telegram command exposed by the bot."""

    name: str
    description_de: str
    description_en: str

    def description(self, language: SupportedLanguage) -> str:
        return self.description_de if language is SupportedLanguage.DE else self.description_en


DEFAULT_LENS = PhilosophicalLens.NEUTRAL
LENS_CHOICES: dict[PhilosophicalLens, str] = dict(LENS_DESCRIPTIONS)

LENS_UI_DESCRIPTIONS: dict[SupportedLanguage, dict[PhilosophicalLens, str]] = {
    SupportedLanguage.DE: {
        PhilosophicalLens.NEUTRAL: "Klar, ruhig und moglichst unverziert.",
        PhilosophicalLens.STOIC: "Trennt Urteil, Kontrolle und Aufmerksamkeit.",
        PhilosophicalLens.EXISTENTIALIST: "Pruft Freiheit, Vermeidung und Verantwortung.",
        PhilosophicalLens.ABSURDIST: "Sucht Reibung zwischen Sinn, Erwartung und Wirklichkeit.",
        PhilosophicalLens.SKEPTICAL: "Pruft Gewissheit, Annahmen und vorschnelle Schlusse.",
    },
    SupportedLanguage.EN: LENS_CHOICES,
}

COMMANDS: tuple[CommandDefinition, ...] = (
    CommandDefinition("start", "Denkraum kurz einfuhren.", "Introduce Denkraum."),
    CommandDefinition("help", "Modi, Befehle und Denker erklaren.", "Show modes, commands, and thinkers."),
    CommandDefinition("quick", "Kurze Reflexion starten.", "Start a brief reflection."),
    CommandDefinition("deep", "Tiefere Reflexion starten.", "Start a deeper reflection."),
    CommandDefinition("weekly", "Wochenmodus starten.", "Start a weekly review."),
    CommandDefinition("weekly_report", "Kompakte Wochenansicht erzeugen.", "Compose a weekly meta-insight."),
    CommandDefinition("mirror", "Den Dialektischen Spiegel erzeugen.", "Generate the Dialectical Mirror."),
    CommandDefinition("parliament", "Aktive innere Stimmen zeigen.", "Surface active inner voices."),
    CommandDefinition("loops", "Starke Muster uber mehrere Eintrage zeigen.", "Show strong recurring loops."),
    CommandDefinition("recall", "Die gerade relevante Erinnerung holen.", "Recall the most relevant earlier note."),
    CommandDefinition("export_recent", "Letzte Eintrage als Markdown exportieren.", "Export recent entries to Markdown."),
    CommandDefinition("lens", "Linse anzeigen oder wechseln.", "Show or change the active lens."),
    CommandDefinition("thinker", "Expliziten Denker anzeigen oder wechseln.", "Show or change the active thinker."),
    CommandDefinition("reset", "Aktuelle Session leeren.", "Clear the current session."),
    CommandDefinition("save", "Aktuelle Session speichern.", "Persist the current session."),
    CommandDefinition("cancel", "Aktuelle Session abbrechen.", "Abort the current flow."),
    CommandDefinition("status", "Status, Modell und Sprache anzeigen.", "Show status, model, and language."),
)

MODE_COMMANDS: dict[str, ConversationMode] = {
    "quick": ConversationMode.QUICK,
    "deep": ConversationMode.DEEP,
    "weekly": ConversationMode.WEEKLY,
}


def command_help_text(language: SupportedLanguage = SupportedLanguage.DE) -> str:
    """Return the full help text shown inside Telegram."""

    command_lines = "\n".join(
        f"/{command.name} - {command.description(language)}" for command in COMMANDS
    )
    lens_lines = "\n".join(
        f"- {lens.value}: {description}"
        for lens, description in LENS_UI_DESCRIPTIONS[language].items()
    )
    thinker_lines = "\n".join(
        f"- {profile.key}: {profile.display_name} -> {profile.lens.value}"
        for profile in THINKER_PROFILES.values()
    )
    if language is SupportedLanguage.DE:
        return (
            "Denkraum hat drei Reflexionshaltungen:\n"
            "- quick: kurz, knapp, schnell zur Klarung\n"
            "- deep: langsamer, druckvoller, fur echten Knotenstoff\n"
            "- weekly: Wochenmuster, Drift und Wiederholung\n\n"
            "Verfugbare Linsen:\n"
            f"{lens_lines}\n\n"
            "Explizite Denker:\n"
            f"{thinker_lines}\n\n"
            "Sprachnote:\n"
            "- Denkraum antwortet standardmaBig auf Deutsch\n"
            "- bei klar englischer Eingabe wechselt er auf Englisch\n\n"
            "Commands:\n"
            f"{command_lines}"
        )
    return (
        "Denkraum works in three reflective postures:\n"
        "- quick: brief clarification with minimal drift\n"
        "- deep: slower excavation with more pressure\n"
        "- weekly: broader review across the week\n\n"
        "Available lenses:\n"
        f"{lens_lines}\n\n"
        "Explicit thinkers:\n"
        f"{thinker_lines}\n\n"
        "Commands:\n"
        f"{command_lines}"
    )


def start_text(language: SupportedLanguage = SupportedLanguage.DE) -> str:
    """Return the concise introduction used by /start."""

    if language is SupportedLanguage.DE:
        return (
            "Willkommen in Denkraum.\n"
            "Das ist ein privater Raum fur Klarheit, nicht fur Selbstoptimierung oder Therapiesprache.\n"
            "Wahle /quick, /deep oder /weekly, oder schreib einfach los.\n"
            "Mit /lens veranderst du die Haltung, mit /thinker den expliziten Denker, mit /status siehst du den aktuellen Zustand."
        )
    return (
        "Welcome to Denkraum.\n"
        "This is a private room for reflective clarity, not a journal feed, productivity tracker, or therapy bot.\n"
        "Choose /quick, /deep, or /weekly, or simply write.\n"
        "Use /lens to shift the stance, /thinker for an explicit philosopher overlay, and /status to inspect the current session."
    )


def normalize_lens(raw: str | None) -> str | None:
    """Normalize a lens key provided via Telegram command arguments."""

    if raw is None:
        return None
    candidate = raw.strip().lower()
    if not candidate:
        return None
    try:
        return PhilosophicalLens(candidate).value
    except ValueError:
        return None


def format_lens_options() -> str:
    """Return the available lens keys in a compact user-facing format."""

    return ", ".join(lens.value for lens in LENS_CHOICES)


def format_thinker_options() -> str:
    """Return the available thinker keys in a compact user-facing format."""

    return ", ".join(profile.key for profile in THINKER_PROFILES.values())


def thinker_help_text(language: SupportedLanguage = SupportedLanguage.DE) -> str:
    """Return a compact explanation of the thinker system."""

    options = format_thinker_options()
    if language is SupportedLanguage.DE:
        return (
            f"Verfugbare Denker: {options}\n"
            "Ein Denker legt einen expliziten Blickwinkel uber die bestehende Linse.\n"
            "Mit /thinker off entfernst du ihn wieder."
        )
    return (
        f"Available thinkers: {options}\n"
        "A thinker adds an explicit reading angle on top of the current lens.\n"
        "Use /thinker off to clear it."
    )


def lens_description(
    lens: PhilosophicalLens,
    language: SupportedLanguage = SupportedLanguage.DE,
) -> str:
    """Return the localized display description for one lens."""

    return LENS_UI_DESCRIPTIONS[language][lens]


__all__ = [
    "COMMANDS",
    "DEFAULT_LENS",
    "LENS_CHOICES",
    "MODE_COMMANDS",
    "command_help_text",
    "format_lens_options",
    "format_thinker_options",
    "lens_description",
    "normalize_lens",
    "normalize_thinker",
    "start_text",
    "thinker_help_text",
]
