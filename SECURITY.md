# Security Policy

## Supported versions

Syringe is in early development and has no published releases yet. Security fixes are made on `main`.

## Reporting a vulnerability

Please don't put vulnerability details in a public issue.

1. If the repository's [Security tab](https://github.com/ajayanilkumar/Syringe/security) shows **Report a vulnerability**, use it. Only the maintainers can see the report.
2. If it doesn't, [open an issue](https://github.com/ajayanilkumar/Syringe/issues/new) that says only that you have a security report. A maintainer will arrange a private way to share the details.

In the private report, include the affected version or commit, the steps to reproduce the problem, and its impact.

## Data that Syringe handles

**LLM and embedding providers.** With a hosted provider, conversation content and tool outputs are sent to that provider. The offline models make no network calls. The `syringe` command and MCP server use a hosted provider automatically if its API key is set; set `SYRINGE_LLM_PROVIDER=offline` and `SYRINGE_EMBEDDING_PROVIDER=offline` to prevent that.

**Observability data.** Observability is off by default. When it is on, Syringe saves conversations, full tool outputs and LLM prompts, unencrypted, to `.syringe/observability.db`. Set `SYRINGE_CAPTURE_PROMPTS=0` to leave out LLM prompt records; conversations and tool outputs are still saved. Treat this file as sensitive, and don't attach it to an issue.

**Saved sessions.** `Syringe.save()`, the `syringe` command and the MCP server write conversations and tool outputs, unencrypted, to `~/.syringe/sessions.db`, or to the path you choose. New files are readable only by your user account on macOS and Linux. Treat this file as sensitive. An agent connected to the MCP server can read every session in it, not only the current project's.

**Observability server.** The server has no authentication. Anyone who can reach it can read and delete captured sessions. It listens on `127.0.0.1` by default. Don't expose it to a network, and stop it when you aren't using it.
