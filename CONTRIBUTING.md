# Contributing to NEUROTRACE X

Thank you for contributing to NEUROTRACE X! Before submitting changes, please review:
- [Architecture Overview](docs/ARCHITECTURE.md)
- [Privacy & Data Handling](docs/PRIVACY.md)
- [Testing Report](docs/TESTING_REPORT.md)

## Local Setup

1. Create a virtual environment and install backend + ML dependencies:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # macOS/Linux: source .venv/bin/activate
   pip install -r backend/requirements.txt
   ```
2. Install frontend dependencies:
   ```bash
   cd frontend
   npm ci
   ```

## Running Verification Checks

```bash
# Backend & ML pipeline tests
pytest -v

# Frontend typecheck and production build
cd frontend
npm run lint
npm run build
```

## Research & Privacy Guardrails

- Keep raw audio/video retention disabled by default (`RETAIN_RAW_RECORDINGS=false`) and ensure temporary uploads are cleaned up after processing.
- Do not make unvalidated clinical diagnostic claims; preserve existing research-prototype disclaimers across API responses, reports, and UI views.
- Never commit raw datasets, `.env` files, or SQLite `.db` artifacts.
