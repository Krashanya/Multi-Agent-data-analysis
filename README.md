# Autonomous Multi-Agent Data Analysis System

Upload a CSV, and a team of LangGraph agents profiles, cleans (with your
approval), detects anomalies, analyzes, visualizes, and compiles a report —
all coordinated by a Supervisor that decides what runs next based on the
current state, rather than a fixed pipeline.

**Status:** Phase 1/2 complete — CSV upload + Profiler Agent (data quality
scoring). Cleaning, Anomaly, Analysis, Visualization, Report agents and
FAISS session memory are being added next.

## Stack
Python · LangChain + LangGraph · Groq API (Llama 3.3 70B / 3.1 8B) ·
pandas · PyOD · Plotly · FAISS · Streamlit

## Local setup

```bash
git clone <your-repo-url>
cd autonomous-data-agent
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Get a free Groq API key at https://console.groq.com, then:

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# edit .streamlit/secrets.toml and paste your real key in
```

Run it:

```bash
streamlit run app.py
```

## Deploying free on Streamlit Community Cloud

1. Push this repo to a **public** GitHub repo.
2. Go to https://share.streamlit.io -> "New app" -> pick your repo/branch, entrypoint `app.py`.
3. In the app's **Settings -> Secrets**, paste:
   ```
   GROQ_API_KEY = "your-real-key"
   ```
4. Deploy. Note: the free tier sleeps after inactivity — first load after
   idle time takes ~30s to wake up.

## Project structure

```
app.py                     Streamlit entrypoint
graph/state.py              shared LangGraph state schema
graph/supervisor.py         LangGraph wiring + routing
graph/agents/profiler.py    Profiler Agent (data quality scoring)
utils/llm.py                Groq client wrapper (model routing: 8B vs 70B)
```
