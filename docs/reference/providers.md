---
description: Choose the LLM and embedding provider for Syringe - OpenAI, Gemini, Anthropic, Hugging Face, local or offline.
---

# LLM providers

Syringe uses two LLMs: a **light** one for most steps, and a **stronger** one to choose topics. You can use the same one for both with `Syringe(llm=...)`.

## Built-in providers

| Provider | Install | Key |
|---|---|---|
| `openai` (default) | `.[openai]` | `OPENAI_API_KEY` |
| `gemini` | `.[gemini]` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` |
| `anthropic` | `.[anthropic]` | `ANTHROPIC_API_KEY` |
| `huggingface` | `.[huggingface]` | `HF_TOKEN` |
| `huggingface-local` | `.[huggingface-local]` | None, runs on your computer |

OpenAI defaults to `gpt-5.4-nano` (light) and `gpt-5.4-mini` (stronger).

## In Python

Switch everything with environment variables:

```bash
export SYRINGE_LLM_PROVIDER=anthropic
export SYRINGE_REASONING_MODEL=...        # optional: a specific model
export SYRINGE_SUMMARY_MODEL=...
```

Or choose in code:

```python
from syringe.llm import create_llm, make_reasoning_llm, make_summary_llm

summary = make_summary_llm()                                    # light
reasoning = make_reasoning_llm(provider="gemini")               # stronger
custom = create_llm(role="reasoning", provider="anthropic")     # the same, by role
```

For a model, a code argument wins over the environment variable, then your `SyringeConfig`, then the provider's default.

## Command line and MCP server

These choose a provider for you:

| Variable | Values | If not set |
|---|---|---|
| `SYRINGE_LLM_PROVIDER` | Any provider above, or `offline` | The first of OpenAI, Gemini and Anthropic with a key, else `offline` |
| `SYRINGE_EMBEDDING_PROVIDER` | `openai`, `gemini`, `offline` | The first of OpenAI and Gemini with a key, else `offline` |

!!! warning
    If a key is set, your messages are sent to that provider. Set both variables to `offline` to prevent that.

## Embeddings

| Class | Runs |
|---|---|
| `OpenAIEmbeddingModel` | OpenAI API |
| `GeminiEmbeddingModel` | Gemini API |
| `SentenceTransformerEmbeddingModel` | On your computer, needs `.[local]` |
| `HashingEmbeddingModel` | Offline, matches by shared words |

Anthropic has no embedding model, so pair it with one of these. A saved session keeps the embedding model it was created with. If you started one offline, create a new session after adding a key.

## Add your own

```python
from syringe.llm import register_provider

register_provider("myprovider", lambda model, **kw: MyLLM(model, **kw),
                  {"summary": "small", "reasoning": "big", "agent": "big"})
```

`MyLLM` is a subclass of `LLMInterface` with a `generate` method. After this, `SYRINGE_LLM_PROVIDER=myprovider` uses it everywhere.
