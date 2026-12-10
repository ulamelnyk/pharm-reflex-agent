import base64
from io import BytesIO
from rdkit import Chem
from rdkit.Chem import Descriptors, QED, Draw, FilterCatalog
from src.schemas import ChemProperties, SearchFilters


# Initialize PAINS (Pan-Assay Interference Compounds) filter catalog once at module load
_params = FilterCatalog.FilterCatalogParams()
_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
_pains_catalog = FilterCatalog.FilterCatalog(_params)


def _mol_to_base64(mol: Chem.Mol) -> str:
    """Render a 2D molecular structure as a base64-encoded PNG image for the UI."""
    img = Draw.MolToImage(mol, size=(300, 300))
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def analyze_molecule(smiles: str, filters: SearchFilters) -> ChemProperties:
    """
    Compute physicochemical descriptors from a SMILES string and validate against
    Lipinski's Rule of Five, PAINS structural alerts, and dynamic agent filters.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ChemProperties(
            is_valid_smiles=False,
            lipinski_violations=["Invalid SMILES string"],
            passed_all_checks=False
        )

    # Compute core physicochemical descriptors
    mw = round(Descriptors.MolWt(mol), 2)
    logp = round(Descriptors.MolLogP(mol), 2)
    hbd = Descriptors.NumHDonors(mol)
    hba = Descriptors.NumHAcceptors(mol)
    tpsa = round(Descriptors.TPSA(mol), 2)
    qed = round(QED.qed(mol), 3)

    # Validate Lipinski's Rule of Five + agent-refined constraints
    violations = []
    if mw > filters.max_mw:
        violations.append(f"Molecular weight {mw} > {filters.max_mw}")
    if logp > filters.max_logp:
        violations.append(f"Lipophilicity (LogP) {logp} > {filters.max_logp}")
    if hbd > 5:
        violations.append(f"H-bond donors {hbd} > 5")
    if hba > 10:
        violations.append(f"H-bond acceptors {hba} > 10")

    lipinski_passed = len(violations) == 0

    # Screen for PAINS (false-positive / promiscuous binders)
    pains_entries = _pains_catalog.GetMatches(mol)
    pains_alerts = [entry.GetDescription() for entry in pains_entries]

    # Final validation verdict
    passed_pains = (len(pains_alerts) == 0) if filters.avoid_toxic_alerts else True
    passed_all = lipinski_passed and passed_pains and (qed >= 0.35)

    if qed < 0.35:
        violations.append(f"Low drug-likeness QED ({qed} < 0.35)")

    return ChemProperties(
        is_valid_smiles=True,
        molecular_weight=mw,
        logp=logp,
        h_bond_donors=hbd,
        h_bond_acceptors=hba,
        tpsa=tpsa,
        qed_score=qed,
        lipinski_passed=lipinski_passed,
        lipinski_violations=violations,
        pains_alerts=pains_alerts,
        passed_all_checks=passed_all,
        image_base64=_mol_to_base64(mol)
    )


if __name__ == "__main__":
    # Quick local sanity check using Gefitinib (approved EGFR inhibitor)
    gefitinib_smiles = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"
    test_filters = SearchFilters(target_name="EGFR")
    result = analyze_molecule(gefitinib_smiles, test_filters)
    print(f"Valid SMILES: {result.is_valid_smiles}")
    print(f"MW: {result.molecular_weight}, LogP: {result.logp}, QED: {result.qed_score}")
    print(f"Passed checks: {result.passed_all_checks}, Violations: {result.lipinski_violations}")