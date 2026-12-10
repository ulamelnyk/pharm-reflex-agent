# PharmReflex: Self-Improving Agentic Pipeline for Early-Stage Drug Discovery

**PharmReflex** is an autonomous, self-improving AI agent built with **LangGraph**, **RDKit**, and **ChromaDB** for early-stage small-molecule drug screening and lead optimization. 

Unlike standard single-pass LLM pipelines that hallucinate chemical properties, PharmReflex combines **structured self-reflection loops** with **deterministic cheminformatics validation** and real biomedical databases (**ChEMBL** & **PubMed**) to iteratively refine its search strategy and accumulate domain rules across experiments.

---

## System Architecture

PharmReflex implements a two-loop self-improvement architecture (inspired by the *Reflexion* agentic pattern):

1. **Intra-Task Self-Reflection Loop (`LangGraph`):**
   - **Planner Node:** Retrieves relevant historical lessons from vector memory (`ChromaDB`) and generates structured `SearchFilters` (`Pydantic`).
   - **Researcher Node:** Queries the official **ChEMBL API** for bioactive compounds ($IC_{50}$) against a human target protein (e.g., `EGFR`) and screens **NCBI PubMed** (`Biopython`) for reported toxicity or clinical trial failures.
   - **Deterministic Validator Node (`RDKit`):** Computes exact physicochemical descriptors (Molecular Weight, $\log P$, H-bond donors/acceptors, TPSA, QED drug-likeness), enforces **Lipinski’s Rule of Five**, and screens out false-positive/promiscuous binders via **PAINS** structural alerts.
   - **Critic Node (Evaluator):** Diagnoses failure bottlenecks (e.g., high lipophilicity $\log P > 5$ driving hepatotoxicity risk or overly restrictive $IC_{50}$ cutoffs), updates search constraints dynamically, and triggers a refined screening iteration.

2. **Cross-Task Episodic Memory (`ChromaDB`):**
   - Generalizable lessons extracted by the Critic are persisted into a local vector store, enabling the Planner to start future screening campaigns for new targets with stronger priors.

```text
[ChromaDB Episodic Memory] ──► (1) Planner (Pydantic Filters)
                                      │
                                      ▼
                               (2) Researcher (ChEMBL + PubMed)
                                      │
                                      ▼
                               (3) RDKit Validator (Lipinski, QED, PAINS)
                                      │
                                      ▼
                               (4) Critic (Self-Reflection) ──► Save Lesson to ChromaDB
                                  │          │
                         [Needs Refinement] [Approved >= 2]
                                  │          │
                                  ▼          ▼
                         Loop to (2)        END ──► Streamlit Dashboard
```

---

## Tech Stack

- **Agent Orchestration:** `LangGraph`, `LangChain`, `Pydantic v2`
- **Cheminformatics & Bio-APIs:** `RDKit`, `chembl-webresource-client`, `Biopython` (NCBI Entrez)
- **LLM & Episodic Memory:** `ChromaDB`, Google Gemini API / Local `Ollama` (`qwen2.5:7b`)
- **Frontend & Visualization:** `Streamlit`, `Pandas`

---

## Quickstart

### 1. Clone & Set Up Virtual Environment
```bash
git clone [https://github.com/ulamelnyk/pharm-reflex-agent.git](https://github.com/ulamelnyk/pharm-reflex-agent.git)
cd pharm-reflex-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file in the root directory:
```env
LLM_PROVIDER=gemini
GEMINI_MODEL=gemini-3.5-flash-lite
GOOGLE_API_KEY=your_google_ai_studio_key
PUBMED_EMAIL=your_email@example.com
```
*(Alternatively, set `LLM_PROVIDER=ollama` to run 100% locally on Apple Silicon).*

### 3. Launch the Interactive Dashboard
```bash
streamlit run app.py
```

---

## Project Structure

```text
pharm-reflex-agent/
├── src/
│   ├── config.py              # Environment settings & Lipinski thresholds
│   ├── schemas.py             # Strict Pydantic data models for state & critique
│   ├── tools/
│   │   ├── chembl_tool.py     # Canonical human target resolution & IC50 mining
│   │   ├── pubmed_tool.py     # Automated toxicity literature retrieval
│   │   └── rdkit_analyzer.py  # Deterministic descriptors, PAINS & 2D rendering
│   ├── memory/
│   │   └── lesson_store.py    # Persistent ChromaDB vector memory
│   └── agent/
│       ├── nodes.py           # Planner, Researcher, Validator, and Critic nodes
│       └── graph.py           # Cyclic LangGraph state machine
├── app.py                     # Streamlit interactive UI
└── requirements.txt
```
