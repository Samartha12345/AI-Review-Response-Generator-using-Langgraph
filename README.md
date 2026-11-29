# AI Review Response Generator using LangGraph

A local LLM application that classifies customer reviews and generates appropriate replies using **LangGraph**, **Ollama**, and **Qwen 2.5 (3B)**. Positive reviews receive a thank-you reply; negative reviews go through structured issue diagnosis before a support response is generated. No paid API key is required.

## Workflow architecture

```mermaid
flowchart TD
    A([START]) --> B[Find sentiment]
    B --> C{Check sentiment}
    C -->|positive| D[Positive response]
    C -->|negative| E[Run diagnosis]
    E --> F[Negative response]
    D --> G([END])
    F --> G
```

The shared state stores the original review, sentiment, optional diagnosis, and final response. Pydantic constrains the sentiment and diagnosis fields. LangGraph executes only the selected branch: two model calls for positive reviews, three for negative reviews.

| Diagnosis field | Allowed values |
| --- | --- |
| Issue type | UX, Performance, Bug, Support, Other |
| Tone | angry, frustrated, disappointed, calm |
| Urgency | low, medium, high |

## Repository structure

```text
AI-Review-Response-Generator-using-Langgraph/
├── notebooks/
│   └── review_reply.ipynb       # Self-contained learning notebook
├── src/
│   └── review_reply/
│       ├── __init__.py
│       ├── __main__.py          # Command-line interface
│       └── workflow.py          # Reusable graph and schemas
├── examples/
│   └── reviews.json            # Example inputs
├── tests/
│   └── test_workflow.py         # Offline branch tests using a fake model
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Installation (Windows / VS Code)

Prerequisites: Python 3.10 or later, Git and [Ollama](https://ollama.com/download).

From PowerShell:

```powershell
git clone https://github.com/Samartha12345/AI-Review-Response-Generator-using-Langgraph.git
cd AI-Review-Response-Generator-using-Langgraph
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Alternatively, with `uv`:

```powershell
uv venv
uv pip install -r requirements.txt
```

Pull the model and check that Ollama is available:

```powershell
ollama pull qwen2.5:3b
ollama list
```

If Ollama is not already running, open it or run `ollama serve` in a separate terminal. The application connects to `http://localhost:11434` by default.

## Run the notebook

Open [notebooks/review_reply.ipynb](notebooks/review_reply.ipynb) in VS Code, select the project's `.venv` Python kernel and run the cells in order. It includes positive and negative examples and a Mermaid graph definition. Notebook outputs are intentionally cleared for version control.

## Run from the terminal

```powershell
python -m review_reply "The app keeps freezing when I try to log in."
python -m review_reply "Great app, very easy to use!"
```

With `uv`, use `uv run --no-sync python -m review_reply "Great app!"` after installing requirements. The CLI also accepts `--model` and `--base-url` overrides.

### Illustrative negative-review output

```json
{
  "review": "The app keeps freezing when I try to log in.",
  "sentiment": "negative",
  "diagnosis": {
    "issue_type": "Bug",
    "tone": "frustrated",
    "urgency": "medium"
  },
  "response": "Sorry about the login issue. Please contact our support team with your device and app version so they can investigate."
}
```

Actual classifications and replies depend on the local model. Positive results omit the diagnosis field.

## Testing

```powershell
python -m pytest -q
```

The tests use a fake model and check routing without a running Ollama server. A real-model smoke test requires the local model to be downloaded and running.

## Limitations and future improvements

- Binary sentiment classification does not explicitly represent neutral or mixed reviews.
- Diagnosis and urgency are inferred from text, not verified against support records.
- Replies are drafts, not automatically sent. Review them before customer use.
- Future extensions: neutral sentiment, human approval, batch processing, and evaluation against labeled customer reviews.

## Technologies

Python · LangGraph · LangChain Ollama · Pydantic · Qwen 2.5 · Jupyter Notebook
