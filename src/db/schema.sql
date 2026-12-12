CREATE TABLE IF NOT EXISTS messages (
  id TEXT PRIMARY KEY,
  ts TEXT NOT NULL,
  sender TEXT NOT NULL,
  receiver TEXT NOT NULL,
  vector_json TEXT NOT NULL,
  model_version TEXT NOT NULL,
  true_attrs_json TEXT,
  translation_json TEXT,
  risk REAL NOT NULL,
  decision TEXT NOT NULL,
  reason TEXT NOT NULL,
  delivered INTEGER NOT NULL,
  latency_ms REAL NOT NULL,
  review_status TEXT,
  rescuer_action_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_messages_ts ON messages(ts DESC);
CREATE INDEX IF NOT EXISTS idx_messages_decision ON messages(decision);
CREATE INDEX IF NOT EXISTS idx_messages_sender ON messages(sender);

CREATE TABLE IF NOT EXISTS policy (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  rules_json TEXT NOT NULL,
  tau_block REAL NOT NULL,
  tau_entropy REAL NOT NULL,
  tau_kl REAL NOT NULL,
  enabled INTEGER NOT NULL DEFAULT 1,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS experiments (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  seed INTEGER NOT NULL,
  params_json TEXT NOT NULL,
  results_path TEXT NOT NULL,
  ts TEXT NOT NULL
);
