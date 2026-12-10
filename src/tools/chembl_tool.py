from typing import List
from chembl_webresource_client.new_client import new_client
from src.schemas import MoleculeCandidate, SearchFilters


def fetch_candidates_from_chembl(filters: SearchFilters, limit: int = 8) -> List[MoleculeCandidate]:
    """
    Query the official ChEMBL database for a target protein and retrieve
    candidate molecules with measured IC50 activity below the specified threshold.
    """
    target_client = new_client.target
    activity_client = new_client.activity

    # Step 1: Resolve target protein name (e.g., "EGFR") to a human ChEMBL target ID
    targets = target_client.filter(
        pref_name__icontains=filters.target_name,
        organism="Homo sapiens"
    ).only(["target_chembl_id", "pref_name"])

    if not targets:
        print(f"[ChEMBL] No human target found for: {filters.target_name}")
        return []

    target_id = targets[0]["target_chembl_id"]
    print(f"[ChEMBL] Found target '{targets[0]['pref_name']}' ({target_id}). Fetching bioactivities...")

    # Step 2: Query IC50 bioactivity records for this target
    activities = activity_client.filter(
        target_chembl_id=target_id,
        standard_type="IC50",
        standard_units="nM",
        standard_value__lte=filters.max_ic50_nm
    ).only([
        "molecule_chembl_id",
        "molecule_pref_name",
        "canonical_smiles",
        "standard_value"
    ])

    candidates: List[MoleculeCandidate] = []
    seen_ids = set()

    for act in activities:
        mol_id = act.get("molecule_chembl_id")
        smiles = act.get("canonical_smiles")
        raw_val = act.get("standard_value")

        if not mol_id or not smiles or not raw_val or mol_id in seen_ids:
            continue

        try:
            ic50_val = float(raw_val)
        except ValueError:
            continue

        seen_ids.add(mol_id)
        candidates.append(
            MoleculeCandidate(
                chembl_id=mol_id,
                name=act.get("molecule_pref_name") or mol_id,
                smiles=smiles,
                ic50_nm=round(ic50_val, 2)
            )
        )

        if len(candidates) >= limit:
            break

    print(f"[ChEMBL] Retrieved {len(candidates)} unique candidate molecules.")
    return candidates


if __name__ == "__main__":
    # Quick local test: search for EGFR inhibitors with IC50 <= 50 nM
    test_filters = SearchFilters(target_name="EGFR", max_ic50_nm=50.0)
    results = fetch_candidates_from_chembl(test_filters, limit=5)
    for mol in results:
        print(f"- {mol.chembl_id} ({mol.name}): IC50 = {mol.ic50_nm} nM | SMILES: {mol.smiles[:30]}...")