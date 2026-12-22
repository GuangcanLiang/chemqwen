"""RDKit chemistry utilities shared across preprocessing, GRPO rewards, and evaluation."""

from __future__ import annotations

from functools import lru_cache

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

_MORGAN_GEN_CACHE: dict[tuple[int, int], rdFingerprintGenerator.FingerprintGenerator64] = {}


def _get_morgan_generator(
    radius: int = 2, n_bits: int = 2048
) -> rdFingerprintGenerator.FingerprintGenerator64:
    key = (radius, n_bits)
    gen = _MORGAN_GEN_CACHE.get(key)
    if gen is None:
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        _MORGAN_GEN_CACHE[key] = gen
    return gen


def parse_mol(smiles: str | None) -> Chem.Mol | None:
    """Safely parse a SMILES string into an RDKit Mol object."""
    if not isinstance(smiles, str):
        return None
    s = smiles.strip()
    if not s or "\n" in s or " " in s or "\t" in s:
        return None
    try:
        return Chem.MolFromSmiles(s)
    except (ValueError, RuntimeError):
        return None


@lru_cache(maxsize=65536)
def canonicalize_smiles(smiles: str | None, isomeric: bool = False) -> str | None:
    """Return RDKit canonical SMILES (default: non-isomeric 2D topology)."""
    mol = parse_mol(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=isomeric)


@lru_cache(maxsize=65536)
def get_inchikey_14(smiles: str | None) -> str | None:
    """Return the first 14 characters (2D connectivity layer) of InChIKey."""
    mol = parse_mol(smiles)
    if mol is None:
        return None
    try:
        ik = Chem.MolToInchiKey(mol)
        return ik[:14] if ik and len(ik) >= 14 else None
    except (ValueError, RuntimeError):
        return None


@lru_cache(maxsize=65536)
def get_molecular_formula(smiles: str | None) -> str | None:
    """Compute standardized Hill-system molecular formula via RDKit."""
    mol = parse_mol(smiles)
    if mol is None:
        return None
    return rdMolDescriptors.CalcMolFormula(mol)


def get_heavy_atom_count(smiles: str | None) -> int:
    """Return number of heavy (non-hydrogen) atoms, or -1 if invalid."""
    mol = parse_mol(smiles)
    if mol is None:
        return -1
    return int(mol.GetNumHeavyAtoms())


def get_murcko_scaffold(smiles: str | None) -> str:
    """Extract achiral Bemis-Murcko scaffold SMILES.

    Acyclic molecules (empty Murcko scaffold) are assigned a unique bucket per
    canonical SMILES so they do not all collapse into one oversized scaffold cluster.
    """
    mol = parse_mol(smiles)
    if mol is None:
        return ""
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    if scaffold:
        return scaffold
    canon = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    return f"ACYCLIC::{canon}"


def morgan_tanimoto(
    pred_smiles: str | None,
    true_smiles: str | None,
    radius: int = 2,
    n_bits: int = 2048,
) -> float:
    """Compute Morgan fingerprint Tanimoto similarity in [0.0, 1.0]."""
    mol_pred = parse_mol(pred_smiles)
    mol_true = parse_mol(true_smiles)
    if mol_pred is None or mol_true is None:
        return 0.0
    gen = _get_morgan_generator(radius=radius, n_bits=n_bits)
    fp_pred = gen.GetFingerprint(mol_pred)
    fp_true = gen.GetFingerprint(mol_true)
    return float(DataStructs.TanimotoSimilarity(fp_pred, fp_true))
