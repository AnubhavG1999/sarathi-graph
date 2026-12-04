# Security

## Privacy model

sarathi-graph injects private notes into a chat, so its main security property is who can see them.

- Recall runs only for the owner, in the owner's own 1:1 chat, in the primary agent context. Groups, subagents,
  cron jobs, other people and unknown sessions get nothing. The gate fails closed: missing or unknown values deny.
- The plugin is read-only and never writes to the graph.
- The embedding sidecar listens on a unix socket in a `0700` directory, with no TCP listener. It works offline
  after a one-time model download.
- Logs and eval output carry node names, scores and counts, never message or note text.

See README.md "Privacy model" for details.

## Reporting a vulnerability

Please report security issues privately, using GitHub's "Report a vulnerability" (private security advisory) on
this repository. Do not open a public issue. Include steps to reproduce, and use synthetic data only. Never send
real graphs, messages or logs.

Issues of particular interest:

- any way for recall to reach a non-owner, a group, a subagent or a cron session;
- any message or note text written to a log;
- any network access by the plugin or the sidecar after install.
