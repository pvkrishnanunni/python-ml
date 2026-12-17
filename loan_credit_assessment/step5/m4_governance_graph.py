"""Step 5: Policy Gate & Human Interrupt (Maker-Checker).

LangGraph state machine:

    START -> policy_gate --(gate passed)--> human_approval --> END
                         |--(gate failed)--> manual_queue   --> END

human_approval pauses with interrupt() and persists state through the
checkpointer until a Senior Credit Manager (Checker) resumes the graph
with Command(resume={...}).
"""
from typing import Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver  # swap for PostgresSaver in prod
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from m3_underwriting_crew import CreditAssessmentBrief

ALLOWED_ACTIONS = {"APPROVE_SANCTION", "REJECT_APPLICATION"}


class UnderwritingState(TypedDict, total=False):
    application_id: str
    maker_id: str                    # user/agent that produced the brief
    brief: dict                      # CreditAssessmentBrief.model_dump()
    retrieved_policy_ids: list[str]  # IDs returned by the Hybrid RAG (Step 4)
    gate_passed: bool
    gate_reason: str
    checker_id: str
    checker_comment: str
    final_status: str


# ---------------------------------------------------------------- policy_gate
def policy_gate(state: UnderwritingState) -> dict:
    """Deterministic check: citations must exist and every one must have been
    retrieved from the policy store. Failing briefs are routed to a human
    queue instead of raising, so the run and its audit trail are preserved."""
    brief = CreditAssessmentBrief(**state["brief"])
    citations = set(brief.policy_citations)
    retrieved = set(state.get("retrieved_policy_ids", []))

    if not citations:
        return {"gate_passed": False, "gate_reason": "MISSING_POLICY_CITATION"}

    unverified = citations - retrieved
    if unverified:
        return {
            "gate_passed": False,
            "gate_reason": f"UNVERIFIED_CITATION: {sorted(unverified)}",
        }
    return {"gate_passed": True, "gate_reason": "OK"}


def route_after_gate(state: UnderwritingState) -> Literal["human_approval", "manual_queue"]:
    return "human_approval" if state["gate_passed"] else "manual_queue"


def manual_queue(state: UnderwritingState) -> dict:
    """Hallucination-suspect briefs never reach the sanction API."""
    return {"final_status": "MANUAL_UNDERWRITING_QUEUE"}


# ------------------------------------------------------------ human_approval
def _is_valid_decision(decision, maker_id: str) -> bool:
    return (
        isinstance(decision, dict)
        and decision.get("action") in ALLOWED_ACTIONS
        and bool(decision.get("checker_id"))
        and decision.get("checker_id") != maker_id  # maker-checker separation
    )


def human_approval_node(state: UnderwritingState) -> dict:
    """Pause until a Checker decides. Re-prompts on an invalid decision."""
    payload = {
        "application_id": state["application_id"],
        "brief": state["brief"],
        "actions": sorted(ALLOWED_ACTIONS),
    }
    while True:
        decision = interrupt(payload)
        if _is_valid_decision(decision, state["maker_id"]):
            break
        payload = {**payload, "error": "Invalid decision or maker == checker"}

    return {
        "final_status": decision["action"],
        "checker_id": decision["checker_id"],
        "checker_comment": decision.get("comment", ""),
    }


# ------------------------------------------------------------------- graph
def build_governance_graph(checkpointer=None):
    g = StateGraph(UnderwritingState)
    g.add_node("policy_gate", policy_gate)
    g.add_node("manual_queue", manual_queue)
    g.add_node("human_approval", human_approval_node)

    g.add_edge(START, "policy_gate")
    g.add_conditional_edges(
        "policy_gate",
        route_after_gate,
        {"human_approval": "human_approval", "manual_queue": "manual_queue"},
    )
    g.add_edge("human_approval", END)
    g.add_edge("manual_queue", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())


__all__ = ["build_governance_graph", "UnderwritingState", "Command"]
