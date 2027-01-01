## Reflection (2027-01-01T11:58:51.768Z)
- **[mock-harness]** (CONFIG / `config`): Factory is using the dry-run 'mock' harness instead of a real coding agent CLI. -> *Fix:* Switch harness.provider in factory.yaml to an installed CLI (e.g. opencode, claude-code, codex, gemini-cli).
