from collections import Counter
from pathlib import Path

from molgenesis.simulation.complex_batch import batch_config, build_graph, designs, prepare
from molgenesis.simulation.molecule import lj_reference_height
import numpy as np
from rdkit import Chem

KNOWN = Path(__file__).resolve().parents[1] / "data" / "known_molecules.csv"


def test_unique_structures_across_batches():
    all_smiles = set()
    for batch in (1, 2):
        cases = designs(KNOWN, batch)
        assert len(cases) == len({c.sample_id for c in cases}) == 100
        assert set(Counter(c.core for c in cases).values()) == {4}
        assert sum(c.family == "chain" for c in cases) == 8
        refs = {c.reference for c in cases if c.reference}
        assert refs == ({"TOAT", "TOAT_Cl_2Br", "PTCDA", "H2Pc"} if batch == 1 else set())
        for case in cases:
            graph, _ = build_graph(case)
            smiles = Chem.MolToSmiles(graph)
            assert smiles not in all_smiles
            all_smiles.add(smiles)


def test_complex_scan_and_ring_labels():
    cfg = batch_config()
    extent = np.subtract(cfg.scan_max, cfg.scan_min)
    np.testing.assert_allclose(extent / cfg.scan_step + 1, [128, 128, 16])
    cases = designs(KNOWN)
    for case in [c for c in cases if c.reference] + [cases[72], cases[-1]]:
        graph, mol, meta = prepare(case)
        assert abs(lj_reference_height(mol.coords, mol.symbols)) < .00006
        assert np.all(np.abs(mol.coords[:, :2]) < cfg.scan_max[:2])
        for group in meta["attachments"]:
            assert graph.GetBondBetweenAtoms(group["attachment_index"], group["group_indices"][0])
        sizes = sorted(map(len, meta["ring_indices"]))
        if case.reference == "H2Pc":
            assert sizes == [5]*4 + [6]*4 + [16]
        elif case.reference == "PTCDA":
            assert sizes == [6]*7
        for ring, center in zip(meta["ring_indices"], meta["ring_centers_A"], strict=True):
            np.testing.assert_allclose(mol.coords[ring].mean(axis=0), center)
