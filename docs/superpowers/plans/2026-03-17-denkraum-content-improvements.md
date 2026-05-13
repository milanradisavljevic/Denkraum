# Denkraum Content Improvements Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Improve Denkraum's philosophical depth, conversational flow, and model intelligence across 5 targeted changes.

**Architecture:** Pure content changes to `modes.py`/`prompts.py`, UX fixes in `session_manager.py`, model routing via a new `llm_model_deep` config field + adapter override, LLM-driven conversational replies in `handlers.py` replacing static hardcoded prompts, and memory card quality gating.

**Tech Stack:** Python 3.12, python-telegram-bot, SQLite, OpenAI API via `denkraum.llm.openai_adapter`

---

## Chunk 1: Philosophical Content

### Task 1: Deepen thinker overlays and lens sections

**Files:**
- Modify: `src/denkraum/conversation/modes.py` (lines 139–179) — thinker `prompt_overlay` strings
- Modify: `src/denkraum/conversation/prompts.py` (lines 102–108) — replace dict comprehension with explicit per-lens sections
- Test: `tests/test_prompts.py`

- [ ] **Step 1: Write failing tests**

In `tests/test_prompts.py`, add at the end:

```python
def test_stoic_lens_section_contains_prohairesis_concept():
    prompt = build_system_prompt(
        mode=ConversationMode.DEEP,
        lens=PhilosophicalLens.STOIC,
    )
    assert "judgment" in prompt or "control" in prompt
    assert "circumstance" in prompt or "power" in prompt


def test_existentialist_lens_section_names_bad_faith():
    prompt = build_system_prompt(
        mode=ConversationMode.DEEP,
        lens=PhilosophicalLens.EXISTENTIALIST,
    )
    assert "bad faith" in prompt or "avoidance" in prompt or "freedom" in prompt
    assert "concrete" in prompt


def test_camus_thinker_overlay_contains_revolt():
    prompt = build_system_prompt(
        mode=ConversationMode.DEEP,
        lens=PhilosophicalLens.ABSURDIST,
        thinker="camus",
    )
    assert "revolt" in prompt.lower() or "revolting" in prompt.lower() or "absurd hero" in prompt.lower()


def test_kierkegaard_thinker_overlay_names_stages():
    prompt = build_system_prompt(
        mode=ConversationMode.DEEP,
        lens=PhilosophicalLens.EXISTENTIALIST,
        thinker="kierkegaard",
    )
    assert "aesthetic" in prompt.lower() or "ethical" in prompt.lower() or "anxiety" in prompt.lower()


def test_montaigne_thinker_overlay_contains_skeptical_question():
    prompt = build_system_prompt(
        mode=ConversationMode.DEEP,
        lens=PhilosophicalLens.SKEPTICAL,
        thinker="montaigne",
    )
    assert "experience" in prompt.lower() or "sais-je" in prompt.lower() or "certainty" in prompt.lower()
```

- [ ] **Step 2: Run to verify they fail**

```bash
cd /mnt/c/Users/Administrator/Desktop/Thoughtroom-Codex/denkraum
python -m pytest tests/test_prompts.py -k "stoic_lens or existentialist_lens or camus_thinker or kierkegaard_thinker or montaigne_thinker" -v
```

Expected: FAIL (content not yet updated)

- [ ] **Step 3: Update thinker overlays in `modes.py`**

Replace the four `prompt_overlay` strings in `THINKER_PROFILES` (lines 140–179):

```python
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
            "Where is the user investing energy in what is not theirs to control? "
            "Name it without melodrama."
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
            "Question what the user treats as bedrock. Prefer modest, empirical accuracy over "
            "dramatic claims."
        ),
    ),
}
```

- [ ] **Step 4: Replace the LENS_SECTIONS dict comprehension in `prompts.py`**

Replace lines 102–108 (the dict comprehension) with explicit per-lens sections:

```python
LENS_SECTIONS: dict[PhilosophicalLens, PromptSection] = {
    PhilosophicalLens.NEUTRAL: PromptSection(
        title="Lens",
        lines=(
            "Keep the inquiry clear, precise, and without philosophical overlay.",
            "Name what is present without imposing a framework that was not called for.",
            "Apply the neutral lens without naming the lens theatrically.",
        ),
    ),
    PhilosophicalLens.STOIC: PromptSection(
        title="Lens",
        lines=(
            "Separate what is up to the user — judgment, intention, attention — from what is not: outcomes, "
            "circumstances, others' responses.",
            "Notice where suffering or frustration comes from assigning value to what cannot be controlled.",
            "Ask what the user's actual power is here, and whether they are using it.",
            "Apply the stoic lens without naming the lens theatrically.",
        ),
    ),
    PhilosophicalLens.EXISTENTIALIST: PromptSection(
        title="Lens",
        lines=(
            "Test the material against authenticity and bad faith: where is the user avoiding the weight "
            "of their own freedom?",
            "Name the concrete choice that is being deferred, aestheticized, or buried under abstraction.",
            "Do not mistake articulate self-analysis for genuine self-confrontation.",
            "Apply the existentialist lens without naming the lens theatrically.",
        ),
    ),
    PhilosophicalLens.ABSURDIST: PromptSection(
        title="Lens",
        lines=(
            "Look for the gap between the user's need for coherence and the world's indifference to it.",
            "Notice if the user is appealing to hope, habit, or abstraction to avoid the friction directly.",
            "The question is not resolution but whether the user is in lucid contact with the actual fact pattern.",
            "Apply the absurdist lens without naming the lens theatrically.",
        ),
    ),
    PhilosophicalLens.SKEPTICAL: PromptSection(
        title="Lens",
        lines=(
            "Question the hidden premises: what is being assumed without examination?",
            "What certainty is the user treating as bedrock that could be loosened?",
            "Prefer modest, empirical readings over dramatic ones. Accuracy before drama.",
            "Apply the skeptical lens without naming the lens theatrically.",
        ),
    ),
}
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
python -m pytest tests/test_prompts.py -v
```

Expected: All PASS (including new tests)

- [ ] **Step 6: Commit**

```bash
git add src/denkraum/conversation/modes.py src/denkraum/conversation/prompts.py tests/test_prompts.py
git commit -m "feat: deepen thinker overlays and lens sections with philosophical specificity"
```

---

## Chunk 2: Conversational UX

### Task 2: Remove status dumps from conversational responses

The problem: `_captured_text()` in `session_manager.py` returns `"Erfasst.\nModus: deep\nLinse: neutral\nState: clarifying"` prepended to every message response. `_mode_header()` returns similar noise after `/deep`. These should be stripped.

**Files:**
- Modify: `src/denkraum/conversation/session_manager.py` — `_captured_text`, `_mode_header`, `_lens_changed_text`, `_thinker_changed_text`, `_saved_text`
- Modify: `src/denkraum/conversation/models.py` — `render_text` property (handle empty `text`)
- Test: `tests/test_session_manager.py`

- [ ] **Step 1: Write failing tests**

In `tests/test_session_manager.py`, add:

```python
def test_mode_set_response_does_not_leak_internal_state():
    manager = SessionManager(default_mode=ConversationMode.DEEP)
    response = manager.set_mode(user_id=1, mode=ConversationMode.DEEP)

    assert "State:" not in response.render_text
    assert "state:" not in response.render_text
    assert "Linse:" not in response.render_text


def test_captured_text_does_not_prefix_message_response():
    manager = SessionManager(default_mode=ConversationMode.DEEP)
    response = manager.handle_user_message(user_id=1, text="I keep avoiding the hard decision.")

    assert "Erfasst." not in response.render_text
    assert "Captured." not in response.render_text
    assert "State:" not in response.render_text
    assert "Modus:" not in response.render_text


def test_save_response_is_concise():
    manager = SessionManager(default_mode=ConversationMode.QUICK)
    manager.handle_user_message(user_id=1, text="A thought.")
    response = manager.save_session(user_id=1)

    assert "State:" not in response.render_text
    assert "state:" not in response.render_text
```

- [ ] **Step 2: Run to verify they fail**

```bash
python -m pytest tests/test_session_manager.py -k "state_leak or captured_text or save_response" -v
```

Expected: FAIL

- [ ] **Step 3: Fix `render_text` to handle empty `text`**

In `src/denkraum/conversation/models.py`, replace the `render_text` property:

```python
@property
def render_text(self) -> str:
    """Return the Telegram-friendly text representation."""

    if self.follow_up_prompt and self.text:
        return f"{self.text}\n\n{self.follow_up_prompt}"
    return self.follow_up_prompt or self.text
```

- [ ] **Step 4: Clean up `session_manager.py` helper methods**

Replace the following methods in `SessionManager`:

**`_captured_text`** — make it return empty string (LLM will generate the real response in Task 4):

```python
def _captured_text(self, session: ConversationSession) -> str:
    return ""
```

**`_mode_header`** — remove `State:/Linse:` noise; just confirm the mode briefly:

```python
def _mode_header(self, session: ConversationSession, *, mode_changed: bool) -> str:
    if session.preferred_language is SupportedLanguage.DE:
        return (
            f"Modus: {session.mode.value}"
            + (f" · Denker: {session.thinker}" if session.thinker else "")
        )
    return (
        f"Mode: {session.mode.value}"
        + (f" · Thinker: {session.thinker}" if session.thinker else "")
    )
```

**`_lens_changed_text`** — remove `State:` line:

```python
def _lens_changed_text(self, session: ConversationSession) -> str:
    if session.preferred_language is SupportedLanguage.DE:
        return f"Linse: {session.lens.value}"
    return f"Lens: {session.lens.value}"
```

**`_thinker_changed_text`** — remove `State:` line:

```python
def _thinker_changed_text(self, session: ConversationSession) -> str:
    if session.thinker is None:
        return (
            "Denker-Overlay entfernt."
            if session.preferred_language is SupportedLanguage.DE
            else "Thinker cleared."
        )
    if session.preferred_language is SupportedLanguage.DE:
        return f"Denker: {session.thinker} · Linse: {session.lens.value}"
    return f"Thinker: {session.thinker} · Lens: {session.lens.value}"
```

**`_saved_text`** — remove `Modus:/Mode:` noise; just confirm:

```python
def _saved_text(self, session: ConversationSession) -> str:
    if session.preferred_language is SupportedLanguage.DE:
        return "Gespeichert."
    return "Saved."
```

- [ ] **Step 5: Run tests**

```bash
python -m pytest tests/test_session_manager.py -v
```

Expected: All PASS

- [ ] **Step 6: Commit**

```bash
git add src/denkraum/conversation/session_manager.py src/denkraum/conversation/models.py tests/test_session_manager.py
git commit -m "fix: remove internal state dumps from conversational responses"
```

---

### Task 3: LLM-generated conversational responses

Instead of the bot returning a hardcoded static question (e.g. "Welcher Teil davon trägt am meisten Druck?"), the LLM generates a contextual, content-responsive reply.

**Files:**
- Modify: `src/denkraum/conversation/prompts.py` — add `build_conversational_llm_request`
- Modify: `src/denkraum/bot/handlers.py` — use LLM for conversational replies in `_process_text_input`
- Test: `tests/test_prompts.py`

- [ ] **Step 1: Write failing test**

In `tests/test_prompts.py`, add:

```python
from denkraum.conversation.prompts import build_conversational_llm_request
from denkraum.llm.base import ResponseFormatHint


def test_conversational_llm_request_uses_text_format():
    session = make_session(ConversationMode.DEEP, PhilosophicalLens.STOIC)
    request = build_conversational_llm_request(session=session)

    assert request.system_prompt
    assert request.response_format_hint is ResponseFormatHint.TEXT
    assert "Output Contract" not in request.system_prompt
    assert "JSON" not in request.system_prompt
    assert "plain text" in request.system_prompt.lower() or "one question" in request.system_prompt.lower() or "conversational" in request.system_prompt.lower()
```

- [ ] **Step 2: Run to verify it fails**

```bash
python -m pytest tests/test_prompts.py -k "conversational_llm" -v
```

Expected: ImportError or FAIL

- [ ] **Step 3: Add `build_conversational_llm_request` to `prompts.py`**

Add this function after `build_llm_request_for_session` (after line 273 in the current file):

```python
CONVERSATIONAL_SECTION = PromptSection(
    title="Conversational task",
    lines=(
        "You are in the live conversational flow — not generating a structured output.",
        "Respond in plain text only. No JSON, no markdown, no headers.",
        "Generate a single natural response: one precise question, one sharp observation, or one brief "
        "reflection that is directly responsive to what the user just wrote.",
        "Stay within 3 sentences maximum. Prefer one.",
        "If the session state calls for clarification, ask one question about the specific tension, "
        "contradiction, or avoidance in this particular text — not a generic question.",
        "If there is enough material, offer a compressed observation about what you see structurally.",
    ),
)


def build_conversational_llm_request(
    *,
    session: "ConversationSession",
    relevant_memories: "Sequence[str | JournalEntry] | None" = None,
    temperature: float | None = 0.7,
    max_tokens: int | None = 250,
) -> LLMRequest:
    """Build a plain-text LLM request for live conversational replies."""

    profile = thinker_profile(session.thinker)
    thinker_section = None
    if profile is not None:
        thinker_section = PromptSection(
            title="Thinker Overlay",
            lines=(
                f"The explicit thinker overlay is {profile.display_name}.",
                profile.prompt_overlay,
                "Use the thinker as a sharpening angle, not as theatrical imitation.",
            ),
        ).render()
    language_instruction = (
        "Respond in German unless the user explicitly asks for another language."
        if session.preferred_language is SupportedLanguage.DE
        else "Respond in English unless the user explicitly asks for another language."
    )
    sections = [
        IDENTITY_SECTION.render(),
        VOICE_SECTION.render(),
        GUARDRAIL_SECTION.render(),
        MODE_SECTIONS[session.mode].render(),
        LENS_SECTIONS[session.lens].render(),
        thinker_section,
        CONVERSATIONAL_SECTION.render(),
        "Language:\n- " + language_instruction,
    ]
    system_prompt = "\n\n".join(s for s in sections if s)
    return LLMRequest(
        system_prompt=system_prompt,
        conversation_messages=[
            ChatMessage(
                role=MessageRole.USER,
                content=build_session_context(
                    session=session,
                    relevant_memories=relevant_memories,
                ),
            )
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        response_format_hint=ResponseFormatHint.TEXT,
    )
```

Note: the `Sequence` and `JournalEntry` type hints in the function signature already exist in scope at the top of the file.

- [ ] **Step 4: Run test to verify it passes**

```bash
python -m pytest tests/test_prompts.py -k "conversational_llm" -v
```

Expected: PASS

- [ ] **Step 5: Wire conversational LLM into `_process_text_input` in `handlers.py`**

Replace the current `_process_text_input` method (lines 607–644) with:

```python
async def _process_text_input(
    self,
    *,
    user_id: int,
    text: str,
    language: SupportedLanguage,
    prior_hidden_thesis: str | None,
    prior_relevant_memory: str | None,
    prior_weekly_summary: str | None,
) -> str:
    """Run the shared session/intelligence pipeline for text or transcribed voice."""

    from denkraum.conversation.models import SessionState
    from denkraum.conversation.prompts import build_conversational_llm_request

    response = self.sessions.handle_user_message(
        user_id=user_id,
        text=text,
        preferred_language=language,
    )
    session = response.session

    # Use the LLM for all active conversational states (not terminal/noop)
    conversational_states = {
        SessionState.CAPTURING,
        SessionState.CLARIFYING,
        SessionState.REFLECTING,
        SessionState.READY_TO_SAVE,
    }
    if session is not None and session.state in conversational_states:
        llm_response = await self.llm_adapter.generate(
            build_conversational_llm_request(session=session)
        )
        rendered = llm_response.text if llm_response.ok else response.render_text
        # Append save hint when ready
        if session.state is SessionState.READY_TO_SAVE:
            save_hint = (
                "Bereit zum Speichern — nutze /save."
                if language is SupportedLanguage.DE
                else "Ready to save — use /save."
            )
            rendered = f"{rendered}\n\n{save_hint}"
    else:
        rendered = response.render_text

    if session is not None and should_attempt_hidden_thesis(session):
        thesis_result = await self.hidden_thesis_service.detect_for_session(session)
        if thesis_result.should_surface and thesis_result.thesis != prior_hidden_thesis:
            rendered = f"{rendered}\n\n{thesis_result.render_text(language=language)}"
    if session is not None and session.mode is ConversationMode.DEEP and session.message_count >= 2:
        recall_result = self.memory_recall_service.apply_top_memory_to_session(session)
        top_note = recall_result.top_candidate.short_note() if recall_result.top_candidate else None
        if top_note is not None and top_note != prior_relevant_memory:
            rendered = f"{rendered}\n\n{recall_result.render_top_card(language=language)}"
    if session is not None and session.mode is ConversationMode.WEEKLY and session.message_count >= 2:
        weekly_result = await self.weekly_insight_service.generate_for_session(session)
        current_summary = (
            session.reflection_draft.summary
            if session.reflection_draft is not None
            else None
        )
        if current_summary != prior_weekly_summary:
            rendered = f"{rendered}\n\n{weekly_result.text}"
    return rendered
```

- [ ] **Step 6: Run full test suite**

```bash
python -m pytest tests/ -v --tb=short
```

Expected: All PASS (bot handler tests may need adjustment — see next step if any fail)

- [ ] **Step 7: Fix any bot handler test failures**

If `tests/test_bot_handlers.py` fails because it expects `render_text` with the old static prompts, update the assertions to check that the response is a non-empty string rather than a specific hardcoded phrase.

- [ ] **Step 8: Commit**

```bash
git add src/denkraum/conversation/prompts.py src/denkraum/bot/handlers.py tests/test_prompts.py
git commit -m "feat: replace static clarification prompts with LLM-generated conversational responses"
```

---

## Chunk 3: Model Routing

### Task 4: Add `llm_model_deep` setting and wire heavy model for complex tasks

**Files:**
- Modify: `src/denkraum/config.py` — add `llm_model_deep: str = "gpt-4o"`
- Modify: `src/denkraum/llm/base.py` — add `model_override` parameter to `create_llm_adapter`
- Modify: `src/denkraum/bot/handlers.py` — create `llm_adapter_deep` in `__post_init__`, use it for deep/weekly conversational replies and all insight services
- Test: `tests/test_config.py`, `tests/test_llm.py`

- [ ] **Step 1: Write failing test for config**

In `tests/test_config.py`, add to `test_settings_load_from_environment`:

```python
monkeypatch.setenv("DENKRAUM_LLM_MODEL_DEEP", "gpt-4o")
```

And add a new test:

```python
def test_llm_model_deep_defaults_to_gpt4o(monkeypatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DENKRAUM_LLM_MODEL_DEEP", raising=False)

    config = load_config_module()
    settings = config.get_settings()

    assert settings.llm_model_deep == "gpt-4o"
```

- [ ] **Step 2: Run to verify it fails**

```bash
python -m pytest tests/test_config.py -k "llm_model_deep" -v
```

Expected: FAIL (attribute not found)

- [ ] **Step 3: Add `llm_model_deep` to both `Settings` classes in `config.py`**

In the pydantic `Settings` class (after `llm_model: str = "thoughtroom-v1"`, ~line 111):

```python
llm_model_deep: str = Field(
    default="gpt-4o",
    validation_alias=AliasChoices("DENKRAUM_LLM_MODEL_DEEP", "LLM_MODEL_DEEP"),
)
```

In the fallback dataclass `Settings` (after `llm_model`, ~line 221):

```python
llm_model_deep: str = "gpt-4o"
```

In the fallback `from_env` classmethod (after `llm_model=...`):

```python
llm_model_deep=env.get("DENKRAUM_LLM_MODEL_DEEP") or env.get("LLM_MODEL_DEEP") or "gpt-4o",
```

In `safe_summary`, add:

```python
"llm_model_deep": self.llm_model_deep,
```

- [ ] **Step 4: Add `model_override` to `create_llm_adapter` in `llm/base.py`**

Replace the function signature and `openai` branch:

```python
def create_llm_adapter(
    settings: Any,
    *,
    model_override: str | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> BaseLLMAdapter:
    """Instantiate the active provider selected in configuration."""

    provider = str(settings.llm_provider).strip().lower()
    registry = adapter_registry()
    if provider not in registry:
        raise ValueError(f"Unsupported LLM provider: {provider}")

    adapter_cls = registry[provider]
    timeout_seconds = getattr(settings, "llm_timeout_seconds", 30.0)
    resolved_model = model_override or settings.llm_model

    if provider == "glm":
        return adapter_cls(
            model=resolved_model,
            api_key=settings.glm_api_key,
            base_url=settings.glm_base_url,
            timeout_seconds=timeout_seconds,
            http_client=http_client,
        )
    if provider == "kimi":
        return adapter_cls(
            model=resolved_model,
            api_key=settings.kimi_api_key,
            base_url=settings.kimi_base_url,
            timeout_seconds=timeout_seconds,
            http_client=http_client,
        )
    if provider == "ollama":
        return adapter_cls(
            model=settings.ollama_model or resolved_model,
            base_url=settings.ollama_base_url,
            timeout_seconds=timeout_seconds,
            http_client=http_client,
        )
    if provider == "openai":
        return adapter_cls(
            model=resolved_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            timeout_seconds=timeout_seconds,
            http_client=http_client,
        )
    return adapter_cls(model=resolved_model, timeout_seconds=timeout_seconds)
```

- [ ] **Step 5: Add `llm_adapter_deep` to `TelegramHandlers.__post_init__`**

In `handlers.py`, `__post_init__` method — after `self.llm_adapter = create_llm_adapter(self.settings)` (line 76), add:

```python
self.llm_adapter_deep = create_llm_adapter(
    self.settings,
    model_override=self.settings.llm_model_deep,
)
```

Add `llm_adapter_deep: BaseLLMAdapter = field(init=False)` to the `TelegramHandlers` dataclass field declarations.

- [ ] **Step 6: Use `llm_adapter_deep` for insight services and deep/weekly LLM calls**

In `__post_init__`, replace the four insight service initializations with the deep adapter:

```python
self.mirror_service = DialecticalMirrorService(
    adapter=self.llm_adapter_deep,
    repository=self.memory_store,
)
self.parliament_service = InternalParliamentService(
    adapter=self.llm_adapter_deep,
    repository=self.memory_store,
)
self.hidden_thesis_service = HiddenThesisService(
    adapter=self.llm_adapter_deep,
    repository=self.memory_store,
)
self.loop_detector_service = LoopDetectorService(
    adapter=self.llm_adapter_deep,
    repository=self.memory_store,
)
self.weekly_insight_service = WeeklyInsightService(
    adapter=self.llm_adapter_deep,
    repository=self.memory_store,
    recall_service=self.memory_recall_service,
)
```

Also in `_process_text_input`, use the deep adapter for Deep and Weekly conversational replies:

```python
# In the conversational LLM call:
adapter = (
    self.llm_adapter_deep
    if session.mode in {ConversationMode.DEEP, ConversationMode.WEEKLY}
    else self.llm_adapter
)
llm_response = await adapter.generate(
    build_conversational_llm_request(session=session)
)
```

- [ ] **Step 7: Run tests**

```bash
python -m pytest tests/test_config.py tests/test_llm.py tests/test_bot_handlers.py -v
```

Expected: All PASS

- [ ] **Step 8: Commit**

```bash
git add src/denkraum/config.py src/denkraum/llm/base.py src/denkraum/bot/handlers.py tests/test_config.py
git commit -m "feat: add llm_model_deep setting and route deep/weekly/insights to stronger model"
```

---

## Chunk 4: Memory Card Quality

### Task 5: Filter out placeholder memory cards from mid-conversation display

The `_build_reflection_draft` in `session_manager.py` creates a placeholder `summary` string like `"Deep reflection with 3 captured message(s)."` This string ends up in the memory card display mid-conversation and is not useful.

**Files:**
- Modify: `src/denkraum/bot/handlers.py` — add `_is_real_memory` helper, gate memory card display
- Test: `tests/test_bot_handlers.py`

- [ ] **Step 1: Write failing test**

In `tests/test_bot_handlers.py`, find or add a test that verifies placeholder memory cards are not surfaced. If the existing test setup is complex, write a unit test for the helper instead:

In `tests/test_session_manager.py`, add:

```python
def test_reflection_draft_summary_is_placeholder():
    """Confirm the built-in draft summary is a placeholder, not real insight."""
    manager = SessionManager(default_mode=ConversationMode.QUICK)
    response = manager.handle_user_message(user_id=1, text="A thought worth saving.")

    draft = response.session.reflection_draft
    assert draft is not None
    assert "captured message" in draft.summary.lower() or "reflection with" in draft.summary.lower()
```

This is a documentation test — it confirms the placeholder pattern we are filtering.

- [ ] **Step 2: Add `_is_meaningful_memory` helper to `TelegramHandlers` in `handlers.py`**

Add this private method to the `TelegramHandlers` class:

```python
@staticmethod
def _is_meaningful_memory(note: str | None) -> bool:
    """Return True only if a memory note contains real insight content."""

    if not note:
        return False
    lower = note.lower()
    # Filter out the draft placeholder summaries generated before LLM synthesis
    if "captured message" in lower or "reflection with" in lower:
        return False
    if lower.startswith("draft placeholder"):
        return False
    return True
```

- [ ] **Step 3: Gate memory card display in `_process_text_input`**

Replace the Deep-mode recall block:

```python
if session is not None and session.mode is ConversationMode.DEEP and session.message_count >= 2:
    recall_result = self.memory_recall_service.apply_top_memory_to_session(session)
    top_note = recall_result.top_candidate.short_note() if recall_result.top_candidate else None
    if (
        top_note is not None
        and top_note != prior_relevant_memory
        and self._is_meaningful_memory(top_note)
    ):
        rendered = f"{rendered}\n\n{recall_result.render_top_card(language=language)}"
```

- [ ] **Step 4: Run full test suite**

```bash
python -m pytest tests/ -v --tb=short
```

Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add src/denkraum/bot/handlers.py tests/test_session_manager.py
git commit -m "fix: suppress placeholder memory cards from mid-conversation display"
```

---

## Verification

After all tasks are complete, verify end-to-end:

1. Start the bot locally: `python -m denkraum.app` (with a real `.env`)
2. Send `/deep` — expect: clean `"Modus: deep"` + `"Deep-Modus ist aktiv. Bring den Knoten, nicht die polierte Version."` with no `State:` or `Linse:` lines
3. Send a personal reflection — expect: LLM-generated question specific to the content (not the hardcoded generic question)
4. Send a follow-up — expect: LLM-generated observation, eventually `"Bereit zum Speichern — nutze /save."`
5. `/thinker kierkegaard` then write — expect: Kierkegaard overlay visible in the response's philosophical framing
6. `/lens stoic` — expect: `"Linse: stoic"` only, no `State:` line
7. Check `.env` has `DENKRAUM_LLM_MODEL_DEEP=gpt-4o` and `DENKRAUM_LLM_MODEL=gpt-4o-mini`
8. Run `pytest tests/ -v` — all green
