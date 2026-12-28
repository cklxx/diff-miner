---
name: triage-and-push-qa
description: Review a confirmed finding with the owning engineer and dispatch a structured QA ticket/card through configured comms resources.
---

# Engineer Confirmation & QA Push Procedure

1. Confirm the issue already has reproducible evidence (and real-GPU verification when applicable).
2. Share the concise summary, exact metric delta, target bucket (`storage_product` vs `metaops_self`), and `repro_cmd` with the owning engineer.
3. Record engineer sign-off (`eng_owner`, `eng_notes`) via `diff-miner issue confirm-eng` or the dashboard.
4. Push to QA via `diff-miner issue push-qa <ISSUE_ID> --channel <channel_id>`, preserving the returned message/ticket receipt in `push_events`.
5. If the finding reveals a reusable diagnostic rule or false-positive boundary, promote it into `knowledge/known_patterns.md` via the Knowledge Base panel.
