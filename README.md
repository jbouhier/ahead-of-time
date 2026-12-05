<p align="center"><img src="src/ahead_of_time/assets/logo.svg" width="128" alt="Pharmacast logo"></p>

# Pharmacast

**Keep Medicaid drug budgets ahead of flu season and price spikes.**
Timestral forecasts prescriptions per state and drug, Mistral Large 4 agents turn them into a budget
and buy-ahead proposals, a human approves. Mistral × ClickHouse hackathon, Paris, 5 Dec 2026.

https://github.com/user-attachments/assets/62428a53-5cad-40fd-bc42-8d84a740ea2b

## Requirements

- Python 3.15 + [uv](https://docs.astral.sh/uv/)
- [just](https://just.systems) (`brew install just`)
- Keys for Mistral, ClickHouse and Langfuse (see [docs/SETUP.md](docs/SETUP.md))
- Optional: Docker (local ClickHouse, container build)

## Install

```bash
just setup   # uv sync + create .env from .env.example, then fill in keys
```

## Commands

```bash
just                  # list all recipes
just smoke            # smoke test: every line should say OK
just ingest           # ClickHouse pulls Medicaid data by URL + builds series
just app              # demo app
just check            # lint + format + type check (Ruff + ty)
just db-up            # local ClickHouse fallback
just share            # public URL to the local app (cloudflared)
just deploy me/space  # Hugging Face Space
```

## Docs

|                          |                                                     |
| ------------------------ | --------------------------------------------------- |
| [SETUP](docs/SETUP.md)   | accounts, `.env`, local ClickHouse, smoke checklist |
| [DEMO](docs/DEMO.md)     | rules, architecture, day-of timeline, demo script   |
| [DEPLOY](docs/DEPLOY.md) | share the prototype (HF Space, cloudflared)         |
| [INGEST](docs/INGEST.md) | get data into ClickHouse                            |
| [LINKS](docs/LINKS.md)   | useful links                                        |

Coding agents: see [CLAUDE.md](CLAUDE.md) and `docs/vendor/`.
