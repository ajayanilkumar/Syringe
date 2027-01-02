# Contributing to Syringe

Thanks for your interest in Syringe. Bug reports, documentation fixes, new providers and new domain protocols are all welcome.

By taking part, you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md). To report a security problem, follow the [security policy](SECURITY.md) instead of opening a detailed public issue.

## Development setup

You need Git and Python 3.10 or newer. Fork the repository on GitHub, then:

```bash
git clone https://github.com/<your-username>/Syringe.git
cd Syringe
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,eval]"
```

You don't need `requirements.txt` for library work. It installs the benchmark baselines, which are large. To run benchmarks, follow [SETUP.md](SETUP.md).

[ENGINEERING.md](ENGINEERING.md) explains the design. Read the relevant section before changing clustering, retrieval or storage.

## Running tests

```bash
python -m pytest -q                             # everything
python -m pytest -q syringe/tests/test_graph.py # one file
```

The suite runs offline and needs no API key. Some tests are skipped unless you have what they need:

| Tests | What they need |
|---|---|
| Live LLM calls | `SYRINGE_LIVE_TESTS=1` and a provider key. These may cost money |
| Postgres and Redis storage | A running Docker daemon |
| CoSQL | The dataset, described in [SETUP.md](SETUP.md) |
| AppWorld and tau2 | Their own environments, described in [SETUP.md](SETUP.md) |

**Known failures:** on a clean checkout, three tests in `test_convmem.py` and three in `test_zep_search_visibility.py` currently fail. They are tracked in [#20](https://github.com/ajayanilkumar/Syringe/issues/20). Your change should not add any others.

## When to add tests

- **New feature:** cover the new behavior.
- **Bug fix:** add a test that fails without the fix.
- **Documentation only:** no tests needed.

Tests live in `syringe/tests/`. Keep them offline by using `HashingEmbeddingModel` with `ExtractiveLLM` or `StubRetrievalLLM`.

## Extending Syringe

| To add | Start from | Notes |
|---|---|---|
| LLM provider | `LLMInterface` in `syringe/llm/base.py` | Implement `generate`. Override `generate_structured` if the provider supports structured output. Register it in `syringe/llm/registry.py` |
| Embedding model | `EmbeddingModel` in `syringe/embeddings/base.py` | Implement `embed` |
| Domain protocol | `Protocol` in `syringe/protocols/base.py` | `syringe/protocols/sql.py` is an example |
| Storage backend | `GraphStore`, `VectorIndex` or `BlobStore` in `syringe/storage/interfaces.py` | Graph stores should pass the shared checks in `syringe/tests/storage/graph_store_contract.py` |

The core library depends only on `numpy` and `pydantic`. Put any other dependency behind an optional extra in `pyproject.toml` and import it only when it is used.

### Observability UI

The UI is a React app in `syringe/observability/ui`. Its [README](syringe/observability/README.md) covers running it locally. Before opening a PR, check that it builds:

```bash
cd syringe/observability/ui
npm ci
npm run build
```

### Documentation

The site is built from `docs/` with MkDocs. To preview it at <http://127.0.0.1:8000>:

```bash
pip install -e ".[docs]"
mkdocs serve
```

Run the code in any example you change, and paste its real output. Before opening a PR, check that `mkdocs build --strict` passes. Changes are published when they reach `main`.

## Pull requests

1. For a large change, open an issue first so we can agree on the approach.
2. Branch from `main` with a prefix that describes the change, such as `feat/`, `fix/`, `docs/` or `chore/`.
3. Keep each PR to one fix or feature.
4. Write commit messages as `<type>: <description>`, for example `fix: keep empty doses valid`.
5. Run the tests.
6. Add user-visible changes to the `Unreleased` section of [CHANGELOG.md](CHANGELOG.md).
7. Explain what changed and why, and point out any breaking change.

Never commit API keys, `.env` files or captured `.syringe/` data.

## Reporting bugs and asking questions

[Open an issue](https://github.com/ajayanilkumar/Syringe/issues/new/choose). For bugs, a short script that reproduces the problem helps most. Remove keys and private data from any logs or traces first.

## License

Contributions are licensed under the [Apache License 2.0](LICENSE), the same license as the project.
