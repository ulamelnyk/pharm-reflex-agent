from typing import List, Optional
from pydantic import BaseModel, Field


class SearchFilters(BaseModel):
    """Search constraints that the agent can dynamically refine after critique."""
    target_name: str = Field(description="Target protein name, e.g., EGFR")
    max_mw: float = Field(default=500.0, description="Maximum allowed molecular weight (Da)")
    max_logp: float = Field(default=5.0, description="Maximum allowed lipophilicity (LogP)")
    max_ic50_nm: float = Field(default=1000.0, description="Maximum IC50 threshold in nM (lower means higher potency)")
    avoid_toxic_alerts: bool = Field(default=True, description="Whether to exclude molecules with PAINS structural alerts")


class ChemProperties(BaseModel):
    """Deterministic physicochemical evaluation results computed by RDKit."""
    is_valid_smiles: bool
    molecular_weight: Optional[float] = None
    logp: Optional[float] = None
    h_bond_donors: Optional[int] = None
    h_bond_acceptors: Optional[int] = None
    tpsa: Optional[float] = None
    qed_score: Optional[float] = None
    lipinski_passed: bool = False
    lipinski_violations: List[str] = Field(default_factory=list)
    pains_alerts: List[str] = Field(default_factory=list)
    passed_all_checks: bool = False
    image_base64: Optional[str] = None


class MoleculeCandidate(BaseModel):
    """Complete profile of a drug candidate."""
    chembl_id: str
    name: Optional[str] = "Unknown"
    smiles: str
    ic50_nm: Optional[float] = None
    chem_props: Optional[ChemProperties] = None
    literature_notes: List[str] = Field(default_factory=list)
    is_approved_by_agent: bool = False
    rejection_reason: Optional[str] = None


class ReflectionCritique(BaseModel):
    """Structured output from the Critic node (Self-Reflection)."""
    has_enough_good_candidates: bool = Field(description="Whether sufficient high-quality candidates were found")
    critique_summary: str = Field(description="Analysis of failures and bottlenecks in the current iteration")
    updated_filters: SearchFilters = Field(description="Refined search filters for the next iteration")
    generalizable_lesson: Optional[str] = Field(
        default=None,
        description="Generalizable rule to store in long-term episodic memory (ChromaDB)"
    )