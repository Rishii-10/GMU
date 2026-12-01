# Beyond Triage / Rural Health Triage POC

All project documentation is in [`docs/`](docs/README.md).

| Document | What it covers |
|---|---|
| [`docs/README.md`](docs/README.md) | Project overview, architecture diagrams, implementation status |
| [`triage-poc/rule_engine_design_final.md`](triage-poc/rule_engine_design_final.md) | Rule engine: CP gate, AHP scorer, adaptive follow-up, validation results |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | System-wide architecture and repository structure |
| [`docs/AGENT1_README.md`](docs/AGENT1_README.md) | Agent 1 LLM extraction layer deep-dive |

## Quick start

Works on Windows, macOS (Apple chip or Intel) and Linux; no GPU needed.

**You need:** Python 3.11, [Ollama](https://ollama.com), internet for the first run, and the project's `.env` file.

1. **Settings.** Put the `.env` file in the repo root (next to this README). Without one, copy `triage-poc/.env.example` to `.env` and set at least `APP_LOGIN_PASSWORD` (one test password for every role).
2. **Install** (from the repo root):

   ```
   cd triage-poc
   python -m venv .venv
   .venv\Scripts\activate            # Windows
   source .venv/bin/activate          # macOS / Linux
   pip install -r requirements.txt
   ```

3. **Local model.** With Ollama running: `ollama pull llama3.2:3b` (about 2 GB). Load it once before starting, so the first message does not time out while it loads: `ollama run llama3.2:3b "hello"`.
4. **Run** (from `triage-poc/`, with the environment active): `python -m streamlit run streamlit_app.py`, open http://localhost:8501, pick a role and enter the password. The first assessment downloads the symptom matcher (about 470 MB, once) and takes about a minute.
5. **Tests** (from `triage-poc/`, Ollama running): `python -m pytest tests -q` (about 10 minutes). On Windows, set `PYTHONIOENCODING=utf-8` first.

**Demo or real services.** `SERVICES_MODE=demo` (the default) keeps road routing and SMS offline. `SERVICES_MODE=real` uses OpenRouteService and Twilio for whichever keys are filled in (`triage-poc/.env.example` lists them); restart the app after changing it.

**Optional, for the stronger baseline only:** `ollama pull llama3.1:8b` (about 4.9 GB), then `BASELINE_MODEL=llama3.1:8b python tests/evaluate_llm.py`.
