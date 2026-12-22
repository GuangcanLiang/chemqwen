"""Unit tests for 5-modality spectral text serialization and prompt builder."""

import random

import numpy as np

from chemqwen.data.prompt_builder import (
    ALL_MODALITIES,
    build_messages,
    build_user_prompt,
    sample_modality_subset,
)
from chemqwen.data.serializer import (
    parse_j_values,
    serialize_c_nmr,
    serialize_h_nmr,
    serialize_hsqc,
    serialize_ir,
    serialize_msms_polarity,
)


def test_parse_j_values_handles_dataset_underscore_format():
    assert parse_j_values("1.9423828125_") == [1.9]
    assert parse_j_values("_1.1267_8.1731_") == [8.2, 1.1]
    assert parse_j_values(None) == []
    assert parse_j_values("") == []
    assert parse_j_values([2.14, 8.85]) == [8.8, 2.1]


def test_nmr_and_hsqc_serialization():
    h_peaks = [
        {"delta": 3.851, "category": "s", "j_values": None, "nH": 3},
        {"delta": 7.423, "category": "dd", "j_values": "1.81_8.44_", "nH": 2},
    ]
    h_str = serialize_h_nmr(h_peaks)
    assert h_str == "7.42 (dd, J=8.4,1.8, 2H); 3.85 (s, 3H)"

    c_peaks = [{"delta (ppm)": 55.34}, {"delta (ppm)": 168.42}]
    c_str = serialize_c_nmr(c_peaks)
    assert c_str == "168.4, 55.3"

    hsqc_peaks = [
        {"13C_centroid": 53.74, "1H_centroid": 4.0001, "nH": 3.0},
        {"13C_centroid": 132.85, "1H_centroid": 8.173, "nH": 1.0},
    ]
    hsqc_str = serialize_hsqc(hsqc_peaks)
    assert hsqc_str == "(132.8, 8.17, 1H); (53.7, 4.00, 3H)"


def test_ir_serialization_distinguishes_broad_vs_sharp_peaks():
    # 1800-point ascending grid from 400 to 4000 cm-1 (step = 2.0 cm-1)
    wn = np.linspace(400.0, 4000.0, 1800, dtype=np.float32)
    # Broad strong O-H band at 3350 cm-1 (sigma=60 -> FWHM ~ 141 cm-1 -> 'br')
    oh_band = 0.90 * np.exp(-0.5 * ((wn - 3350.0) / 60.0) ** 2)
    # Sharp strong C=O band at 1720 cm-1 (sigma=2.5 -> FWHM ~ 5.9 cm-1 -> omit 'br')
    co_band = 1.00 * np.exp(-0.5 * ((wn - 1720.0) / 2.5) ** 2)
    spec = oh_band + co_band

    ir_str = serialize_ir(spec)
    assert "3350(s,br)" in ir_str or "3349(s,br)" in ir_str or "3351(s,br)" in ir_str
    assert "1720(s)" in ir_str or "1719(s)" in ir_str or "1721(s)" in ir_str
    # Descending wavenumber order
    first_wn = int(ir_str.split("(")[0])
    assert first_wn > 3000


def test_msms_merges_collision_energies_and_filters_noise():
    s10 = [[204.065, 100.0], [186.055, 50.0]]
    s20 = [[204.065, 100.0], [186.055, 90.0], [50.0, 0.5]]  # 50.0 is noise (<2%)
    s40 = [[101.038, 100.0]]
    out = serialize_msms_polarity([s10, s20, s40])
    assert "204.1(100)" in out
    assert "186.1(90)" in out
    assert "101.0(100)" in out
    assert "50.0" not in out


def test_prompt_builder_and_modality_dropout_distribution():
    rng = random.Random(123)
    full_cnt = 0
    no_mf_cnt = 0
    n = 2000
    for _ in range(n):
        inc_mf, mods = sample_modality_subset(rng)
        assert len(mods) >= 1
        if inc_mf and mods == ALL_MODALITIES:
            full_cnt += 1
        if not inc_mf:
            no_mf_cnt += 1

    assert 0.60 < full_cnt / n < 0.70
    assert 0.07 < no_mf_cnt / n < 0.13

    spectra = {
        "h_nmr": "7.20 (s, 6H)",
        "c_nmr": "128.4",
        "hsqc": "(128.4, 7.20, 1H)",
        "ir": "3035(m,sh)",
        "msms_pos": "79.1(100)",
        "msms_neg": "",
    }
    up = build_user_prompt("C6H6", spectra, active_modalities=("h_nmr", "c_nmr"), include_formula=True)
    assert "Molecular Formula: C6H6" in up
    assert "1H-NMR" in up
    assert "13C-NMR" in up
    assert "IR (" not in up
    msgs = build_messages(up, target_smiles="c1ccccc1")
    assert len(msgs) == 3
    assert msgs[-1]["content"] == "c1ccccc1"
