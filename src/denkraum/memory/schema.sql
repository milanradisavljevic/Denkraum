CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    mode TEXT NOT NULL,
    lens TEXT NOT NULL,
    preferred_language TEXT NOT NULL DEFAULT 'de',
    thinker TEXT,
    state TEXT NOT NULL,
    clarification_started INTEGER NOT NULL DEFAULT 0,
    has_saveable_reflection_draft INTEGER NOT NULL DEFAULT 0,
    generated_summary TEXT,
    generated_hidden_thesis TEXT,
    generated_insight_text TEXT,
    generated_clarifying_question_1 TEXT,
    generated_clarifying_question_2 TEXT,
    mirror_control TEXT,
    mirror_distortion TEXT,
    mirror_avoidance TEXT,
    mirror_future_self TEXT,
    relevant_memory_note TEXT,
    compressed_truth TEXT,
    saveable_entry TEXT,
    mirror_text TEXT,
    mirror_generated_at TEXT,
    extracted_themes TEXT NOT NULL DEFAULT '[]',
    mentioned_entities TEXT NOT NULL DEFAULT '[]',
    loop_tags TEXT NOT NULL DEFAULT '[]',
    confidence_score REAL,
    score_metadata TEXT NOT NULL DEFAULT '{}',
    started_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_user_message_at TEXT,
    completed_at TEXT,
    cancelled_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_sessions_user_updated_at
ON sessions (user_id, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_sessions_user_state
ON sessions (user_id, state);

CREATE TABLE IF NOT EXISTS session_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    body TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_session_messages_session_created_at
ON session_messages (session_id, created_at ASC);

CREATE TABLE IF NOT EXISTS journal_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER UNIQUE REFERENCES sessions(id) ON DELETE SET NULL,
    user_id INTEGER NOT NULL,
    mode TEXT NOT NULL,
    lens TEXT NOT NULL,
    preferred_language TEXT NOT NULL DEFAULT 'de',
    thinker TEXT,
    body TEXT NOT NULL,
    summary TEXT,
    hidden_thesis TEXT,
    insight_text TEXT,
    clarifying_question_1 TEXT,
    clarifying_question_2 TEXT,
    mirror_control TEXT,
    mirror_distortion TEXT,
    mirror_avoidance TEXT,
    mirror_future_self TEXT,
    relevant_memory_note TEXT,
    compressed_truth TEXT,
    saveable_entry TEXT,
    mirror_text TEXT,
    mirror_generated_at TEXT,
    extracted_themes TEXT NOT NULL DEFAULT '[]',
    mentioned_entities TEXT NOT NULL DEFAULT '[]',
    loop_tags TEXT NOT NULL DEFAULT '[]',
    confidence_score REAL,
    score_metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_journal_entries_user_created_at
ON journal_entries (user_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_journal_entries_user_mode_created_at
ON journal_entries (user_id, mode, created_at DESC);
