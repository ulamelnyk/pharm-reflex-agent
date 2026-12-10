from langgraph.graph import StateGraph, END
from src.agent.nodes import (
    AgentState,
    planner_node,
    researcher_node,
    validator_node,
    critic_node
)
from src.schemas import SearchFilters


def should_continue(state: AgentState) -> str:
    """Conditional edge: decide whether to loop back for refinement or finish."""
    if state["is_complete"]:
        return "end"
    return "refine"


def build_pharm_reflex_graph():
    """Compile the self-improving LangGraph workflow."""
    workflow = StateGraph(AgentState)

    workflow.add_node("planner", planner_node)
    workflow.add_node("researcher", researcher_node)
    workflow.add_node("validator", validator_node)
    workflow.add_node("critic", critic_node)

    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "researcher")
    workflow.add_edge("researcher", "validator")
    workflow.add_edge("validator", "critic")

    workflow.add_conditional_edges(
        "critic",
        should_continue,
        {
            "refine": "researcher",
            "end": END
        }
    )

    return workflow.compile()


def run_agent_pipeline(user_goal: str, target_name: str) -> AgentState:
    """Convenience helper to execute the full agent pipeline from start to finish."""
    app = build_pharm_reflex_graph()
    initial_state: AgentState = {
        "user_goal": user_goal,
        "target_name": target_name,
        "iteration": 1,
        "past_lessons": [],
        "filters": SearchFilters(target_name=target_name),
        "candidates": [],
        "approved_candidates": [],
        "critique_history": [],
        "is_complete": False
    }
    return app.invoke(initial_state)


if __name__ == "__main__":
    # End-to-end terminal test of the self-improving agent
    final_state = run_agent_pipeline(
        user_goal="Find potent, orally bioavailable EGFR inhibitors with low hepatotoxicity risk",
        target_name="EGFR"
    )
    print("\n=== FINAL SUMMARY ===")
    print(f"Total iterations run: {final_state['iteration'] - 1}")
    print(f"Approved candidates: {len(final_state['approved_candidates'])}")
    for c in final_state["approved_candidates"]:
        print(f"  * {c.chembl_id} ({c.name}) | IC50: {c.ic50_nm} nM | QED: {c.chem_props.qed_score}")
    print("\nCritique Log:")
    for log in final_state["critique_history"]:
        print(" ", log)