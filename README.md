# ⬡ Synapse — Autonomous Multi-Agent Data Analysis Studio

Upload a raw CSV. A team of specialized LangGraph agents profiles it, proposes
a cleaning plan for you to approve, flags anomalies, runs statistical analysis
with a natural-language Q&A interface, auto-generates visualizations, and
compiles everything into a downloadable report — all coordinated by a
**Supervisor** that decides which agent runs next by inspecting the current
state, rather than a fixed, hardcoded pipeline.

Built to explore genuine agentic orchestration (not just chained prompts):
human-in-the-loop approval gates, deterministic-compute-plus-LLM-narration on
every agent, and cross-session memory via FAISS.

## How it works

```
CSV Upload
    │
    ▼
┌─────────────┐      ┌──────────────────┐      ┌─────────────┐
│  Profiler   │─────▶│ Cleaning Agent   │─────▶│  Anomaly    │
│  Agent      │      │ (human approves  │      │  Agent      │
│ (quality    │      │  the plan before │      │  (PyOD +    │
│  score)     │      │  it's applied)   │      │  reasons)   │
└─────────────┘      └──────────────────┘      └──────┬──────┘
                                                        │
      ┌─────────────────────────────────────────────────┘
      ▼
┌─────────────┐      ┌──────────────────┐      ┌─────────────┐
│  Analysis   │─────▶│  Visualization   │─────▶│   Report    │
│  Agent      │      │  Agent           │      │   Agent     │
│ (stats +    │      │ (LLM picks chart │      │ (compiles   │
│  NL Q&A)    │      │  specs, Plotly   │      │  everything │
│             │      │  renders them)   │      │  to HTML)   │
└─────────────┘      └──────────────────┘      └─────────────┘

     All of this is coordinated by a LangGraph Supervisor that
     re-evaluates state after every step and routes accordingly —
     see graph/supervisor.py. A single "Autopilot" click runs every
     remaining step automatically; each agent's section can also be
     run individually to inspect results one at a time.
```

Every agent follows the same design pattern: **deterministic computation
(pandas/PyOD/Plotly) first, LLM narration second.** This keeps results
reproducible and keeps the LLM from ever hallucinating a column name, a
broken chart spec, or an invalid statistic — it only ever writes prose about
numbers that were already computed correctly.

## Features

- **Profiler Agent** — data quality score (0–100), missing-value breakdown, duplicate detection, dtype/distribution summary
- **Cleaning Agent** — proposes duplicate-removal, imputation, and column-drop actions with LLM-written rationale; **nothing is applied until you review and approve each action** in an editable table
- **Anomaly Agent** — PyOD Isolation Forest flags unusual rows; per-row z-score analysis identifies which specific columns caused the flag, explained in plain English
- **Analysis Agent** — summary stats, correlation detection, categorical breakdowns, plus a **natural-language Q&A box** with conversation memory for follow-up questions
- **Visualization Agent** — the LLM only proposes chart specs (type + columns) as JSON; every spec is validated against the actual dataframe before Plotly renders it, so a bad LLM suggestion never crashes the app
- **Report Agent** — compiles quality score, cleaning log, anomalies, analysis, and charts into a single downloadable, self-contained HTML report with one LLM-written executive summary
- **Supervisor routing** — a real conditional state machine (not a fixed chain): `route_next()` inspects state after every agent and decides what runs next, pausing naturally at the human-approval gate
- **FAISS session memory** — each completed session is embedded (locally, via `sentence-transformers`, no paid API) and stored; future uploads surface similar past analyses automatically

## Tech stack

Python · LangChain + LangGraph · Groq API (Llama 3.3 70B / 3.1 8B) · pandas ·
PyOD · Plotly · FAISS · sentence-transformers · Streamlit · Jinja2

**Model routing:** cheap/fast tasks (cleaning-plan JSON, chart-spec selection)
use Llama 3.1 8B; tasks where writing quality matters (analysis narrative,
Q&A, executive summary) use Llama 3.3 70B.

## Local setup

```bash
git clone <your-repo-url>
cd synapse-data-agent
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Get a free Groq API key at [console.groq.com](https://console.groq.com), then:

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# edit .streamlit/secrets.toml and paste your real key in
```

Run it:

```bash
streamlit run app.py
```

Upload a CSV, click **Analyze Dataset**, review and approve the cleaning
plan, then either click **Run Remaining Steps Automatically** (Supervisor
autopilot) or work through each agent's section individually.

## Deploying free on Streamlit Community Cloud

1. Push this repo to a **public** GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → select your repo/branch, entry point `app.py`.
3. Under **Advanced settings → Secrets**, paste:
   ```
   GROQ_API_KEY = "your-real-key"
   ```
4. Deploy.

**Notes on the free tier:**
- The app sleeps after inactivity — first load after idle time takes ~30s to wake up.
- The `reports/` folder and the FAISS index live on the app's ephemeral filesystem, so they reset whenever the app sleeps or redeploys. Session memory persists within a single "awake" period but not indefinitely on the free tier.

## Project structure

```
app.py                              Streamlit entrypoint / UI
.streamlit/config.toml              theme (light, coffee-brown palette)
.streamlit/secrets.toml.example     template for your Groq API key

graph/state.py                      shared LangGraph state schema
graph/supervisor.py                 Supervisor: conditional routing logic
graph/agents/profiler.py            data quality scoring
graph/agents/cleaner.py             cleaning plan proposal + human-approved application
graph/agents/anomaly.py             PyOD anomaly detection + explanations
graph/agents/analysis.py            stats, correlations, natural-language Q&A
graph/agents/visualization.py       LLM chart-spec selection + validated Plotly rendering
graph/agents/report.py              HTML report compilation + FAISS memory hook

memory/faiss_store.py               session embedding storage + similarity search
utils/llm.py                        Groq client wrapper, model routing (8B/70B)

requirements.txt
```

## Design decisions worth knowing

- **Human-in-the-loop is handled outside the graph**, not via a LangGraph
  checkpointer/interrupt. The graph runs to completion or to the point where
  it needs human input, then hands control back to Streamlit; once the user
  approves an action, invoking the graph again resumes exactly where it left
  off, since the router just checks what's already been set in state.
- **The LLM never writes chart code or applies data transformations
  directly.** For visualization, it only returns a JSON spec (chart type +
  columns), which is validated against the real dataframe before any
  rendering happens. For cleaning, candidate actions are generated
  deterministically from computed statistics; the LLM only adds a rationale
  sentence. This keeps the app from crashing on a bad LLM output and keeps
  every numeric claim traceable back to pandas, not to the model's guess.
- **PDF export was deliberately left out.** Libraries like `weasyprint` need
  a system-level headless browser or binary that's brittle to install
  cross-platform (especially on Windows). The HTML report opens anywhere and
  can be printed to PDF from any browser if needed.
- **FAISS memory degrades gracefully.** If `faiss-cpu` or
  `sentence-transformers` fail to import on a given machine, the feature
  silently disables itself rather than crashing the rest of the app.
