# AI Travel Planner using LLM, RAG, and Agents

This project is a complete M.Tech-level mini system that generates structured travel itineraries from user preferences and budget constraints.

It combines:
- **RAG** (Retrieval-Augmented Generation) using **FAISS** + sentence embeddings
- **LLM generation** using **FLAN-T5**
- **Agent-based orchestration** (Budget Agent, Retrieval Agent, Itinerary Agent)
- **Streamlit UI** for interactive usage

---

## Project Structure

```text
travel_planner/
│
├── data/
│   ├── tourism_dataset.csv
│   ├── travel_details.csv
│
├── src/
│   ├── data_loader.py
│   ├── rag.py
│   ├── agents.py
│   ├── model.py
│   ├── utils.py
│
├── app.py
├── requirements.txt
├── notebook.ipynb
└── README.md
```

---

## How It Works

### 1) Data Preprocessing
- Loads two datasets
- Drops null and invalid rows
- Converts cost fields to numeric
- Creates `total_cost = accommodation + transportation`
- Removes duplicates and noisy rows

### 2) RAG Pipeline
- Converts each destination row into a text document
- Embeds documents using `sentence-transformers` (`all-MiniLM-L6-v2`)
- Stores vectors in a FAISS index
- Retrieves top-k relevant documents for user query

### 3) Agent-Based Design
- **Budget Agent**: filters destinations by `total_cost <= budget`
- **Retrieval Agent**: fetches relevant context from FAISS
- **Itinerary Agent**: calls FLAN-T5 with strict context-only prompt

### 4) LLM Generation
- Uses `google/flan-t5-base` from Hugging Face
- Prompt enforces:
  - strict output structure
  - context-only answer
  - no hallucinated destinations

### 5) Post-Processing
- Cleans repeated lines
- Ensures required sections exist
- Uses fallback structured output if model output is malformed

---

## Output Format (Strict)

```text
Day 1:
- Place:
- Activity:

Day 2:
- Place:
- Activity:

Budget:
- Estimated cost:

Tips:
- Tip 1
- Tip 2
```

---

## Setup and Run

### Recommended (Viva/Demo) — choose one

#### Option A: Streamlit UI (best for demo)

1. Open terminal inside `travel_planner/`
2. (Optional but recommended) Activate venv:

```bash
# Windows (PowerShell)
.\.venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Add API keys in `.env` (DO NOT commit this file):

```env
TAVILY_API_KEY=...
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
```

- You can run with only `TAVILY_API_KEY` (research-mode + emergency mode).
- For full LLM synthesis, add either OpenAI or Anthropic key.

5. Run app:

```bash
streamlit run app.py
```

Then open the shown URL (e.g. `http://localhost:8501`).

#### Option B: CLI (no GUI, terminal-only)

Run the non-Streamlit version:

```bash
python cli_app.py --origin "Pune, India" --destination "Kyoto, Japan" --days 3 --interests Food History --pace Moderate --profile Solo --provider "Tavily AI"
```

Tips:
- Add `--json` to print raw JSON only.
- Provider failover order is automatic (Tavily/Anthropic/OpenAI → Emergency mode).

#### Option C: Jupyter Notebook (step-by-step explanation)

- Open: `notebook_web_rag_agentic_travel_planner.ipynb`
- Run cells in order:
  - dependencies
  - load `.env`
  - web search + scrape
  - chunking + embeddings + FAISS
  - retrieval
  - itinerary generation + timeline printout

---

## Google Colab Instructions

1. Upload the `travel_planner` folder or datasets to Colab.
2. Open `notebook_web_rag_agentic_travel_planner.ipynb` (Web RAG version).
3. Run cells in order:
   - install dependencies
   - load `.env` keys / set secrets
   - web search + scrape
   - build in-memory vector store
   - run retrieval + generation

---

## Architecture Summary (For Viva)

- **RAG Layer** grounds generation using retrieved destination context, reducing hallucination.
- **LLM Layer (FLAN-T5)** transforms retrieved facts into a natural, structured itinerary.
- **Agent Layer** decomposes logic into independent units:
  - budget control
  - semantic retrieval
  - itinerary generation

This separation improves maintainability, explainability, and extensibility.

---

## Notes

- First run may take time due to model downloads.
- For low-memory systems, use a smaller model or lower `top_k`.
- If no destinations match budget, app safely prompts for a higher budget.
