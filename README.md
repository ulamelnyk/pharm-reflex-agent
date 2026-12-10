# 🧬 PharmReflex: Self-Improving Agentic Pipeline for Early-Stage Drug Discovery

**PharmReflex** is an autonomous, self-improving AI agent built with **LangGraph**, **RDKit**, and **ChromaDB** for early-stage small-molecule drug screening and lead optimization. 

Unlike standard single-pass LLM pipelines that hallucinate chemical properties, PharmReflex combines **structured self-reflection loops** with **deterministic cheminformatics validation** and real biomedical databases (**ChEMBL** & **PubMed**) to iteratively refine its search strategy and accumulate domain rules across experiments.

---

## 🏗️ System Architecture

PharmReflex implements a two-loop self-improvement architecture (inspired by the *Reflexion* agentic pattern):

1. **Intra-Task Self-Reflection Loop (`LangGraph`):**
   - **Planner Node:** Retrieves relevant historical lessons from vector memory (`ChromaDB`) and generates structured `SearchFilters` (`Pydantic`).
   - **Researcher Node:** Queries the official **ChEMBL API** for bioactive compounds ($IC_{50}$) against a human target protein (e.g., `EGFR`) and screens **NCBI PubMed** (`Biopython`) for reported toxicity or clinical trial failures.
   - **Deterministic Validator Node (`RDKit`):** Computes exact physicochemical descriptors (Molecular Weight, log P, H-bond donors/acceptors, TPSA, QED drug-likeness), enforces **Lipinski’s Rule of Five**, and screens out false-positive/promiscuous binders via **PAINS** structural alerts.
   - **Critic Node (Evaluator):** Diagnoses failure bottlenecks (e.g., high lipophilicity log P > 5 driving hepatotoxicity risk or overly restrictive IC 50 cutoffs), updates search constraints dynamically, and triggers a refined screening iteration.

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
