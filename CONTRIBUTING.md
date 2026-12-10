# Contributing

Thanks for helping. Atlas is small on purpose: a harness, not a framework. The best changes make conversations feel more natural or faster without adding a setting or a dependency.

## Set up

You need Python 3.11+, Node 22+, and a running chat model and speech service. Any OpenAI-compatible server works for development.

```sh
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
npm --prefix web ci
cp -n .env.example .env        # point ATLAS_LLM_URL and ATLAS_SPEECH_URL at your services
.venv/bin/atlas check          # both lines should say ok
```

Run the server and the page with live reload, in two terminals:

```sh
.venv/bin/atlas                # http://localhost:8787 (API)
npm --prefix web run dev       # http://localhost:5173 (page; proxies /api to 8787)
```

## Before you open a pull request

```sh
.venv/bin/pytest -q
.venv/bin/ruff check . && .venv/bin/ruff format --check .
npm --prefix web run build
```

For anything on the path from speech to sound (`session.py`, `speech.py`, `llm.py`, `chunker.py`, the mic or player), run `python scripts/call_check.py` with the same questions before and after, and put both medians in the pull request.

## Conventions

- **Scope.** One change per pull request. Say what changes for someone talking to Atlas.
- **Python.** Formatted by `ruff format`. Keep decision logic pure and in `turns.py` or `chunker.py`, so it can be tested without a network. Session behavior gets a test in `tests/test_session.py` with the fake providers there.
- **Web.** Components use design tokens only (see [docs/design-system.md](docs/design-system.md)). Every interactive element needs an accessible name and a visible focus state.
- **Protocol.** Any change to `/api/live` events updates [docs/protocol.md](docs/protocol.md) and `web/src/live/protocol.ts` in the same pull request.
- **Dependencies.** Add one only when the alternative is more than a page of code, and say why in the pull request.
- **Commits.** Imperative subject under 72 characters ("Hold tool calls until a reply is adopted"), body explaining why.
- **Changelog.** Add a line under "Unreleased" in [CHANGELOG.md](CHANGELOG.md) for anything a user would notice.

## Releases

Maintainers tag `vX.Y.Z` on `main` after updating `CHANGELOG.md` and the version in `pyproject.toml` and `src/atlas/__init__.py`. Versions follow [Semantic Versioning](https://semver.org); the `/api/live` protocol is part of the public interface.

By contributing you agree that your work is released under the [MIT license](LICENSE), and to follow the [code of conduct](CODE_OF_CONDUCT.md).
