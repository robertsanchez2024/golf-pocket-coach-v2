# Contributing

## Standards

- **High cohesion:** each file does one job.
- **Low coupling:** files know as little as possible about each other.
- **KISS:** use the simplest thing that works.
- **YAGNI:** don't build for needs we don't have yet.
- **DRY, with care:** share code only when it's truly the same idea, not just code that looks alike.

Keep each pull request to one change, and add tests for new behavior.

## Checks

GitHub Actions runs these on every pull request. Run them yourself first.

Backend, from `backend/` with the virtual environment active (setup steps are in the [README](README.md#run-the-backend)):

```
pip install -r requirements-dev.txt
ruff format .
ruff check .
mypy
pytest
```

Frontend, from `frontend/`:

```
npm ci
npm run format
npm run lint
npm run build
npm test
```

| Tool | What it catches |
|---|---|
| Ruff, Prettier | Formatting, so reviews are about the code and not its layout. Ruff also finds common Python mistakes |
| mypy, TypeScript | Values of the wrong type, such as using a body point that wasn't found |
| ESLint | Common React and JavaScript mistakes |
| pytest, Vitest | Behavior that changed by accident |
