"""Unit tests for RDKit chemistry utilities."""

from chemqwen.data.chemistry import (
    canonicalize_smiles,
    get_heavy_atom_count,
    get_inchikey_14,
    get_molecular_formula,
    get_murcko_scaffold,
    morgan_tanimoto,
)


def test_canonicalize_strips_stereochemistry_consistently():
    # (R)- and (S)-alanine should collapse to the same 2D canonical SMILES & InChIKey-14
    r_ala = "C[C@H](N)C(=O)O"
    s_ala = "C[C@@H](N)C(=O)O"
    c1 = canonicalize_smiles(r_ala, isomeric=False)
    c2 = canonicalize_smiles(s_ala, isomeric=False)
    assert c1 is not None
    assert c1 == c2
    assert "@" not in c1
    assert get_inchikey_14(r_ala) == get_inchikey_14(s_ala)

    # E/Z alkenes should also collapse when isomeric=False
    e_butene = "C/C=C/C"
    z_butene = "C/C=C\\C"
    assert canonicalize_smiles(e_butene, isomeric=False) == canonicalize_smiles(
        z_butene, isomeric=False
    )


def test_invalid_and_whitespace_smiles_rejected():
    assert canonicalize_smiles("not_a_smiles") is None
    assert canonicalize_smiles("CCO extra text") is None
    assert canonicalize_smiles("CCO\nCCN") is None
    assert canonicalize_smiles("") is None
    assert canonicalize_smiles(None) is None


def test_formula_scaffold_and_tanimoto():
    aspirin = "CC(=O)Oc1ccccc1C(=O)O"
    assert get_molecular_formula(aspirin) == "C9H8O4"
    assert get_heavy_atom_count(aspirin) == 13
    assert get_murcko_scaffold(aspirin) == "c1ccccc1"
    # Acyclic molecules get distinct buckets
    assert get_murcko_scaffold("CCO") != get_murcko_scaffold("CCCO")
    assert get_murcko_scaffold("CCO").startswith("ACYCLIC::")

    assert morgan_tanimoto(aspirin, aspirin) == 1.0
    sim = morgan_tanimoto("CC(=O)Oc1ccccc1C(=O)O", "Oc1ccccc1C(=O)O")
    assert 0.2 < sim < 1.0
    assert morgan_tanimoto("invalid", aspirin) == 0.0
