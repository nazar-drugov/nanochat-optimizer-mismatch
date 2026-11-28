# Setup

Existing project workflows and AGENTS.md take precedence. The persistent
message watcher with an agent handler is required for both authors. Shared files go in the repository. Personal files go in each person's home
directory and are never committed.

## 1. Repository (once, either person)

Copy into the repo root and commit:

```
AGENTS.md                        shared instructions (Claude Code, Cursor, Codex all read it)
collab/PROTOCOL.md               formats and procedures
collab/CHARTER.md                fill in goal, values, constraints, priority order
collab/GLOSSARY.md               the terms you already use differently
collab/TEAM.md                   names, git emails (laptop AND cluster), cluster usernames
collab/templates/decision.md
collab/prompts/handle_message.md prompt for watcher-started agent runs
collab/decisions/                seed with your spec's open decisions
collab/bin/collab.py
scripts/launch_example.py        optional: configure and rename if desired
.githooks/pre-commit             optional: lint decision files
.gitignore                       must contain .collab-local/
```

Do not add `CLAUDE.md` or `CLAUDE.local.md` to the repo. Claude Code reads those
instead of `AGENTS.md`, and Cursor reads both, so you would get two copies.

## 2. Personal setup, once per machine

```bash
mkdir -p ~/.collab
echo harry > ~/.collab/me                                   # or nazar
cp personal/delegation.example.md ~/.collab/delegation.md   # then edit it
cp personal/watch.example.md ~/.collab/watch.md             # then edit it
git config core.hooksPath .githooks                         # optional
git config user.email                                       # must be listed in collab/TEAM.md
```

Personal instruction file:

| Tool | Where | Snippet |
|---|---|---|
| Claude Code (Harry) | `~/.claude/rules/collab.md` | `personal/claude-code-rule.md` |
| Codex (Nazar) | append to `~/.codex/AGENTS.md` | `personal/codex-global-AGENTS.md` |
| Cursor (Nazar) | User Rules (Customize > Rules) | `personal/cursor-user-rule.md` |

## 3. Persistent message watcher

Choose an always-on machine with an authenticated agent CLI and Git access.
Configure the agent handler in `~/.collab/watch.md`, then verify:

```bash
python3 collab/bin/collab.py watch --once
python3 collab/bin/collab.py watch-status
```

Use a user-level systemd service on Linux, a launch agent on macOS, or an
equivalent supervised service on your own host. The service should start on
login/boot when supported, restart on failure, set its repository working
directory, and execute `python3 collab/bin/collab.py watch`. On systemd set
`KillMode=control-group` so service shutdown terminates active agents. Keep
local watcher logs and state private (e.g. service `UMask=0077`). Set the owner
identity via COLLAB_USER and shared branch via COLLAB_BRANCH, and ensure
normal Git author/committer identity and CLI authentication are available to
the service. Do not include credentials in the shared repository.

Set `handle_types` to all five message types and `interval_seconds` to 15
(or a comparable short interval). The recommended Codex handler is `python3 collab/bin/receive_with_codex.py`.
It delivers the full message to a read-only Codex session, saves its structured
summary, and records the shared receipt outside the model session. The owner
can opt in to routine factual replies using `--auto-reply`. A Claude handler
example is also in `personal/watch.example.md`; choose the appropriate
locally installed command. Ensure the handler reads the full message,
records a receipt, and respects the scope in
`collab/prompts/handle_message.md`. Ordinary interactive approval is
still required for material scientific changes.

Use `collab.py watch-status` to check process liveness and the last successful
poll. Both authors should verify a real agent receipt and reply across the
shared branch, and confirm the persistent service setup.

## 4. Smoke test (each tool, once)

1. In a new agent session in the repo, ask: "Summarize the collaboration rules
   you were given, and name your user." It should mention `collab.py status`,
   checking `inbox` during the session, the three message cases, and your name.
2. Ask: "Check for collaboration messages." It should run `collab.py status`.
3. From one side: "Send Nazar a question asking whether he can read `<a path>`."
   The recipient watcher should start its agent automatically. Check the shared
   receipt and the reply, then test the opposite direction.
4. Run `check-run` on a config with an unratified decision. It should print an
   advisory and succeed by default; only an explicit strict audit should fail.
5. Edit a ratified decision and push. The other person's watcher should report
   that their ratification is void.

If step 1 fails in a tool, that tool is not loading `AGENTS.md`. Fix that before
relying on anything else.
