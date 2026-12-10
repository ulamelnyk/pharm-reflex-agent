from typing import List
from chembl_webresource_client.new_client import new_client
from src.schemas import MoleculeCandidate, SearchFilters


def fetch_candidates_from_chembl(filters: SearchFilters, limit: int = 8) -> List[MoleculeCandidate]:
    """
    Query the official ChEMBL database for a human single-protein target
    and retrieve candidate molecules with measured IC50 activity below the threshold.
    """
    target_client = new_client.target
    activity_client = new_client.activity

    # Step 1: Search for human SINGLE PROTEIN targets matching the query
    targets = list(
        target_client.filter(
            pref_name__icontains=filters.target_name,
            organism="Homo sapiens",
            target_type="SINGLE PROTEIN"
        ).only(["target_chembl_id", "pref_name"])[:10]
    )

    # Fallback if exact single-protein filter returns nothing
    if not targets:
        targets = list(
            target_client.filter(
                pref_name__icontains=filters.target_name,
                organism="Homo sapiens"
            ).only(["target_chembl_id", "pref_name"])[:10]
        )

    if not targets:
        print(f"[ChEMBL] No human target found for: {filters.target_name}")
        return []

    # Prefer well-known canonical targets (e.g., CHEMBL203 for EGFR) or shortest canonical name
    canonical_map = {
        "EGFR": "CHEMBL203",
        "BRAF": "CHEMBL5145",
        "JAK2": "CHEMBL2971",
        "HER2": "CHEMBL1824",
        "ERBB2": "CHEMBL1824",
    }
    upper_name = filters.target_name.strip().upper()
    if upper_name in canonical_map:
        target_id = canonical_map[upper_name]
        target_label = f"{upper_name} (Canonical Human Target)"
    else:
        # Pick the target with the shortest non-chimera name
        clean_targets = [t for t in targets if "chimera" not in t["pref_name"].lower()]
        chosen = sorted(clean_targets or targets, key=lambda x: len(x["pref_name"]))[0]
        target_id = chosen["target_chembl_id"]
        target_label = chosen["pref_name"]

    print(f"[ChEMBL] Found target '{target_label}' ({target_id}). Fetching bioactivities...")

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
    test_filters = SearchFilters(target_name="EGFR", max_ic50_nm=50.0)
    results = fetch_candidates_from_chembl(test_filters, limit=5)
    for mol in results:
        print(f"- {mol.chembl_id} ({mol.name}): IC50 = {mol.ic50_nm} nM | SMILES: {mol.smiles[:30]}...")