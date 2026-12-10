from typing import List, TypedDict
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama

from src.config import settings
from src.schemas import MoleculeCandidate, ReflectionCritique, SearchFilters
from src.tools.chembl_tool import fetch_candidates_from_chembl
from src.tools.pubmed_tool import search_toxicity_literature
from src.tools.rdkit_analyzer import analyze_molecule
from src.memory.lesson_store import LessonMemoryStore


class AgentState(TypedDict):
    """Shared state passed between nodes in the LangGraph workflow."""
    user_goal: str
    target_name: str
    iteration: int
    past_lessons: List[str]
    filters: SearchFilters
    candidates: List[MoleculeCandidate]
    approved_candidates: List[MoleculeCandidate]
    critique_history: List[str]
    is_complete: bool


def get_llm():
    """Initialize either Google Gemini API or local Ollama model based on .env config."""
    if settings.llm_provider.lower() == "ollama":
        return ChatOllama(model=settings.ollama_model, temperature=0.1)
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key
    )


memory_store = LessonMemoryStore()


def planner_node(state: AgentState) -> dict:
    """
    Node 1: Retrieve relevant lessons from episodic memory and formulate
    initial search filters using structured LLM output.
    """
    print(f"\n--- [Iteration {state['iteration']}] PLANNER NODE ---")
    lessons = memory_store.retrieve_relevant_lessons(state["user_goal"], n_results=3)

    llm = get_llm().with_structured_output(SearchFilters)
    lessons_block = "\n".join(f"- {l}" for l in lessons) if lessons else "None yet."

    prompt = (
        f"You are a senior computational medicinal chemist.\n"
        f"User Goal: {state['user_goal']}\n"
        f"Target Protein: {state['target_name']}\n"
        f"Lessons from past experiments:\n{lessons_block}\n\n"
        f"Define initial SearchFilters (target_name, max_mw, max_logp, max_ic50_nm, avoid_toxic_alerts) "
        f"to discover potent, orally bioavailable, low-toxicity drug candidates."
    )

    initial_filters: SearchFilters = llm.invoke([HumanMessage(content=prompt)])
    initial_filters.target_name = state["target_name"]

    return {
        "past_lessons": lessons,
        "filters": initial_filters,
        "critique_history": []
    }


def researcher_node(state: AgentState) -> dict:
    """
    Node 2: Query ChEMBL for active molecules and PubMed for toxicity/safety notes.
    """
    print(f"--- [Iteration {state['iteration']}] RESEARCHER NODE ---")
    filters = state["filters"]
    raw_candidates = fetch_candidates_from_chembl(filters, limit=6)

    for cand in raw_candidates:
        cand.literature_notes = search_toxicity_literature(
            compound_name=cand.name or cand.chembl_id,
            target_name=filters.target_name,
            max_articles=2
        )

    return {"candidates": raw_candidates}


def validator_node(state: AgentState) -> dict:
    """
    Node 3: Deterministic RDKit screening (Lipinski's Rule of Five, QED, PAINS).
    Eliminates LLM hallucinations in physicochemical calculations.
    """
    print(f"--- [Iteration {state['iteration']}] RDKIT VALIDATOR NODE ---")
    filters = state["filters"]
    validated: List[MoleculeCandidate] = []
    approved: List[MoleculeCandidate] = []

    for cand in state["candidates"]:
        props = analyze_molecule(cand.smiles, filters)
        cand.chem_props = props

        if props.passed_all_checks:
            cand.is_approved_by_agent = True
            approved.append(cand)
        else:
            cand.is_approved_by_agent = False
            reasons = props.lipinski_violations + props.pains_alerts
            cand.rejection_reason = "; ".join(reasons) if reasons else "Failed drug-likeness criteria"

        validated.append(cand)

    print(f"[Validator] Approved {len(approved)}/{len(validated)} candidates.")
    return {
        "candidates": validated,
        "approved_candidates": approved
    }


def critic_node(state: AgentState) -> dict:
    """
    Node 4 (Self-Reflection): Evaluate screening results, diagnose failure modes,
    refine search constraints for the next loop, and store generalizable lessons.
    """
    print(f"--- [Iteration {state['iteration']}] CRITIC (SELF-REFLECTION) NODE ---")
    approved_count = len(state["approved_candidates"])
    current_iter = state["iteration"]

    # Build a diagnostic summary of rejected vs approved candidates
    diagnostics = []
    for c in state["candidates"]:
        status = "APPROVED" if c.is_approved_by_agent else f"REJECTED ({c.rejection_reason})"
        lit = c.literature_notes[0][:150] if c.literature_notes else "No literature"
        diagnostics.append(
            f"- {c.chembl_id} ({c.name}) | IC50={c.ic50_nm}nM | MW={c.chem_props.molecular_weight} | "
            f"LogP={c.chem_props.logp} | QED={c.chem_props.qed_score} | Status: {status} | PubMed: {lit}"
        )

    llm = get_llm().with_structured_output(ReflectionCritique)
    prompt = (
        f"You are an AI Research Critic evaluating early-stage drug screening results.\n"
        f"Goal: {state['user_goal']}\n"
        f"Current Iteration: {current_iter} of {settings.max_reflection_iterations}\n"
        f"Current Filters: {state['filters'].model_dump_json()}\n"
        f"Approved Candidates Count: {approved_count} (Target: at least 2 strong candidates)\n\n"
        f"Candidate Diagnostics:\n" + "\n".join(diagnostics) + "\n\n"
        f"Instructions:\n"
        f"1. If approved_count >= 2, set has_enough_good_candidates=True.\n"
        f"2. Otherwise, diagnose why candidates failed (e.g., high LogP causing hepatotoxicity risk, "
        f"MW > 500, or overly strict IC50 returning too few hits) and adjust updated_filters accordingly.\n"
        f"3. Provide a concise generalizable_lesson that can help future searches for similar targets."
    )

    critique: ReflectionCritique = llm.invoke([
        SystemMessage(content="Analyze screening failures rigorously and refine search parameters."),
        HumanMessage(content=prompt)
    ])

    # Persist lesson into ChromaDB episodic memory
    if critique.generalizable_lesson:
        memory_store.add_lesson(state["target_name"], critique.generalizable_lesson)

    updated_history = state["critique_history"] + [
        f"Iteration {current_iter}: {critique.critique_summary}"
    ]

    # Preserve target name in updated filters
    next_filters = critique.updated_filters
    next_filters.target_name = state["target_name"]

    done = critique.has_enough_good_candidates or (current_iter >= settings.max_reflection_iterations)

    return {
        "filters": next_filters,
        "critique_history": updated_history,
        "iteration": current_iter + 1,
        "is_complete": done
    }