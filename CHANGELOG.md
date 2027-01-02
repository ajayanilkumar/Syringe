# Changelog

Notable changes to Syringe are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

These changes will form the first release, `0.1.0`.

### Added

- Three-tier session memory made up of topic clusters, turns and tool artifacts
- `inject_messages()` to add conversation turns, with `observe()` and `flush()` for streaming
- `draw()` to build context within a token budget, plus `draw_user_history()`, `draw_summary()` and `draw_roles()`
- LLM providers for OpenAI, Gemini, Anthropic and Hugging Face, and an offline mode that needs no API key
- Protocols for data analytics, software engineering, research and SQL
- Standalone storage adapters for Postgres, pgvector, Redis, S3 and the local filesystem. These are experimental and not yet connected to the main `Syringe` graph
- `Syringe.save()` and `Syringe.load()`, which keep a session across restarts in a local SQLite file
- A `syringe` command (`ingest`, `draw`, `ls`, `rm`) and a local MCP server (`syringe mcp`), so agents such as Claude Code can save and recall sessions
- Optional session tracing with a local console for inspecting it
- Benchmark runners for LoCoMo and LongMemEval, CoSQL, CORAL, AppWorld, tau-bench and tau2-bench
- A documentation site built from `docs/`, with examples, a demo notebook, an architecture guide and benchmark results
- Contributing, publishing, security and conduct guides, with issue and pull request templates

[Unreleased]: https://github.com/ajayanilkumar/Syringe/commits/main
