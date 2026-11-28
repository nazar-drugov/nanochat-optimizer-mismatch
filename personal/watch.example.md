---
# Copy to ~/.collab/watch.md and configure for your own tool.
interval_seconds: 15
# Optional desktop notification (choose the command appropriate to your host).
notify:
# A real agent handler is required for both authors. Choose one of these
# examples after confirming the installed CLI and owner authorization.
# Recommended Codex adapter: a read-only agent returns a structured summary;
# the receiver records a receipt and local note. Add --auto-reply only with
# the owner's standing authorization for routine factual replies.
# handler: python3 collab/bin/receive_with_codex.py
# handler: claude -p "Handle collaboration message $COLLAB_MSG_ID according to collab/prompts/handle_message.md."
handler:
handle_types: [request, question, reply, notice, ack]
max_handler_runs_per_hour: 30
max_parallel_handlers: 2
handler_timeout_seconds: 300
---

Use a persistent service under your own user account. Verify it with
`collab.py watch-status` and a real receipt from the collaborator.
