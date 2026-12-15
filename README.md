# Field Copilot

[![CI](https://github.com/GiorgosFoteinopoulos/field-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/GiorgosFoteinopoulos/field-copilot/actions/workflows/ci.yml)

A learning project: an LLM agent that helps telecom field technicians on their way to a network fault. It answers questions about the ticket, the customer and the network element, and shows each user only what their role is allowed to see.

Built step by step with Python, Pydantic, LangGraph and FastAPI. All data in this repository is fictional.

## Run it

```
uv sync
uv run field-copilot
uv run pytest
```

## Progress

- [x] Course 0: project setup (uv, src layout, ruff, pytest, Git)
- [x] Course 1: domain models with Pydantic and a validated seed dataset
- [x] Course 2: repository layer
- [x] Course 3: role-based access policy
- [x] Course 4: configuration and the first LLM call
- [x] Course 5: tools
- [x] Course 6: the LangGraph agent
- [x] Course 7: memory, persistence and human-in-the-loop
- [x] Course 8: FastAPI service
- [ ] Course 9: RAG with PostgreSQL and pgvector
- [ ] Course 10: testing, CI, Docker