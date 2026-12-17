import sys, types
from typing import Literal
from pydantic import BaseModel

# Stub the Step 3 model so the test does not need CrewAI installed.
m3 = types.ModuleType("m3_underwriting_crew")
class CreditAssessmentBrief(BaseModel):
    application_id: str
    applicant_masked_id: str
    bureau_score: int
    calculated_dti: float
    risk_grade: Literal["GRADE_A", "GRADE_B", "GRADE_C", "REJECT"]
    recommended_amount: float
    interest_rate: float
    policy_citations: list[str]
    summary_rationale: str
m3.CreditAssessmentBrief = CreditAssessmentBrief
sys.modules["m3_underwriting_crew"] = m3

from langgraph.types import Command
from m4_governance_graph import build_governance_graph

def brief(citations):
    return CreditAssessmentBrief(
        application_id="APP-2091", applicant_masked_id="XXXX1234",
        bureau_score=760, calculated_dti=0.42, risk_grade="GRADE_B",
        recommended_amount=1500000.0, interest_rate=10.5,
        policy_citations=citations, summary_rationale="test").model_dump()

def cfg(tid): return {"configurable": {"thread_id": tid}}

# 1. Happy path: interrupt, then checker approves
g = build_governance_graph()
out = g.invoke({"application_id": "APP-2091", "maker_id": "agent-maker",
                "brief": brief(["POL-DTI-04", "POL-SCORE-02"]),
                "retrieved_policy_ids": ["POL-DTI-04", "POL-SCORE-02", "POL-KYC-01"]}, cfg("t1"))
assert "__interrupt__" in out, out
print("paused payload:", out["__interrupt__"][0].value["actions"])
res = g.invoke(Command(resume={"action": "APPROVE_SANCTION", "checker_id": "SCM-117", "comment": "ok"}), cfg("t1"))
assert res["final_status"] == "APPROVE_SANCTION" and res["checker_id"] == "SCM-117", res
print("approve ok:", res["final_status"], res["gate_reason"])

# 2. Hallucinated citation -> manual queue, no interrupt
out = g.invoke({"application_id": "APP-2092", "maker_id": "agent-maker",
                "brief": brief(["POL-FAKE-99"]),
                "retrieved_policy_ids": ["POL-DTI-04"]}, cfg("t2"))
assert "__interrupt__" not in out and out["final_status"] == "MANUAL_UNDERWRITING_QUEUE", out
print("unverified ok:", out["gate_reason"])

# 3. Empty citations -> manual queue
out = g.invoke({"application_id": "APP-2093", "maker_id": "agent-maker",
                "brief": brief([]), "retrieved_policy_ids": []}, cfg("t3"))
assert out["final_status"] == "MANUAL_UNDERWRITING_QUEUE" and out["gate_reason"] == "MISSING_POLICY_CITATION"
print("empty ok")

# 4. Maker cannot approve own brief; invalid decision re-prompts
g2 = build_governance_graph()
out = g2.invoke({"application_id": "APP-2094", "maker_id": "agent-maker",
                 "brief": brief(["POL-DTI-04"]), "retrieved_policy_ids": ["POL-DTI-04"]}, cfg("t4"))
out = g2.invoke(Command(resume={"action": "APPROVE_SANCTION", "checker_id": "agent-maker"}), cfg("t4"))
assert "__interrupt__" in out and "error" in out["__interrupt__"][0].value, out
out = g2.invoke(Command(resume={"action": "BOGUS", "checker_id": "SCM-2"}), cfg("t4"))
assert "__interrupt__" in out
out = g2.invoke(Command(resume={"action": "REJECT_APPLICATION", "checker_id": "SCM-2"}), cfg("t4"))
assert out["final_status"] == "REJECT_APPLICATION"
print("maker-checker + re-prompt ok")
print("ALL PASSED")
