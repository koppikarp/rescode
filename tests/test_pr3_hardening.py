"""Regression tests for PR #3-prevention code hardening."""

from __future__ import annotations

import argparse
import unittest
from unittest.mock import patch

import numpy as np

from rescode import cli
from rescode.ctmc_dual import _extract_interval_flanks_and_leaves
from rescode.genetics import encode_codons
from rescode.mdl_dual import scan_alignment_all_frames
from rescode.pass2 import design_bystander_free_switches
from rescode.transfer_matrix import kadane_mdl_segments, profile_alignment_5frame


class TestPR3Hardening(unittest.TestCase):
    def test_kadane_edge_guards(self):
        scores = np.array([1.0, 2.0, -0.5, 3.0], dtype=np.float64)
        for use_cpp in (True, False):
            self.assertEqual(kadane_mdl_segments(scores, min_len=0, use_cpp=use_cpp), [])
            self.assertEqual(kadane_mdl_segments(scores, min_len=-5, use_cpp=use_cpp), [])
            self.assertEqual(kadane_mdl_segments(scores, min_len=2, max_segs=0, use_cpp=use_cpp), [])
            self.assertEqual(kadane_mdl_segments(np.array([], dtype=np.float64), min_len=1, use_cpp=use_cpp), [])

    def test_profile_alignment_empty_and_oob_codons(self):
        empty = np.zeros((0, 0), dtype=np.int32)
        out = profile_alignment_5frame(empty, np.zeros(0, dtype=np.float64), use_cpp=True)
        self.assertEqual(out["w_obs_4d"].shape, (5, 0))

        # Include -1 and >= 64 out-of-range sentinel codons; must not crash or corrupt valid counts
        seq = np.array(
            [
                [0, 16, 64, 99, -1, 20],
                [0, 17, 65, -2, 100, 21],
            ],
            dtype=np.int32,
        )
        w = np.array([0.0, 1.0], dtype=np.float64)
        out_cpp = profile_alignment_5frame(seq, w, use_cpp=True)
        self.assertTrue(np.all(np.isfinite(out_cpp["w_obs_4d"])))
        self.assertTrue(np.all(np.isfinite(out_cpp["w_stop_cov"])))

    def test_extract_flanks_valid_col_m0_marks_gaps_and_stops(self):
        # ATG (sense), TAA (stop -> -1), -1 (gap), GCC (sense)
        seq = np.array(
            [
                [14, 48, -1, 37],
                [14, 48, -1, 37],
            ],
            dtype=np.int32,
        )
        leaf_states, _, _, valid_col = _extract_interval_flanks_and_leaves(seq, 0, 4, "-0")
        self.assertTrue(bool(valid_col[0]))
        self.assertFalse(bool(valid_col[1]))
        self.assertFalse(bool(valid_col[2]))
        self.assertTrue(bool(valid_col[3]))
        self.assertEqual(int(leaf_states[0, 1]), -1)
        self.assertEqual(int(leaf_states[0, 2]), -1)

    def test_pass2_non_multiple_of_3_and_alt_codon_1b(self):
        # Construct a synthetic CDS with length not divisible by 3 (trailing 1 nt)
        # Ensure at least one synonymous F0 / +1 stop switch exists (e.g., TCG -> TCA makes CGA? No: CCC -> CCA, etc.)
        cds_base = "ATG" + "GCT" * 6 + "TCG" + "ATG" + "GCT" * 6 + "A"
        # Should not raise IndexError on bystander check
        switches = design_bystander_free_switches(cds_base, 0, 42, "+1")
        self.assertIsInstance(switches, list)
        # Also verify exact alt_codon_1b on a known +1 switch:
        # F0: [TCC (S), TAG (*)?] use F0: [CTC (L), GAA (E)] -> +1 starts at nt 1: TCG (S) | A?
        # Use F0: c0="TTC"(F), c1="AGA"(R) -> +1 codon at nt 1..3 is "TCA"(S) -> C>A at nt 2 gives "TAA"(*) while F0 TTC->TTA is L (not syn).
        # Use F0: c0="CTG"(L), c1="AAA"(K) -> +1 codon at nt 1..3 is "TGA"(*) already.
        # Use F0: c0="CCG"(P), c1="AGT"(S) -> F0 nt 2 G>A: CCA(P, syn!), +1 codon at nt 1..3: CGA(R)->CAA(Q).
        # Use F0: c0="GCA"(A), c1="GAG"(E) -> F0 nt 2 A>G: GCG(A).
        # For +1 stop at nt 2 (3rd pos of F0 c0): ref_cf = b1 b2 d0; syn F0 -> b0 b1 x.
        # Take F0 c0="CTA"(L) -> +1 codon "TAG"(*), or c0="CTC"(L) (syn: CTT,CTA,CTG), c1="AGT"(S): +1 "TCA" -> wait "TCA"->TAA is C>A (CTA=L, syn!).
        cds_sw = "ATG" + "GCT" + "CTC" + "AGT" + "GCT" * 3
        # nt_start=3 (codon 1: GCT), frame=+1 -> off=1 -> ov_off_start = 3 + ((1-3)%3) = 4
        # c0="CTC" is at nt 6..8, so +1 codon "TCA" is at cf_s=7..9 (which is index 2 in +1 starting at nt 4: [4..6], [7..9])
        # So alt_codon_1b for cf_s=7 must be ((7 - 4)//3) + 1 = 2!
        sws = design_bystander_free_switches(cds_sw, 3, 18, "+1")
        hits = [s for s in sws if s["cds_nt_1based"] == 9]  # nt index 8 (C in CTC)
        self.assertTrue(hits, f"Expected synonymous +1 stop switch at nt 9; got {sws}")
        self.assertTrue(hits[0]["alt_aa_change"].startswith("S2*"), f"Unexpected alt_aa_change: {hits[0]}")

    def test_cli_dual_scan_forwards_species_and_exon_bounds(self):
        fake_rec = {
            "tx_id": "ENST_FAKE",
            "species": ["hg38", "mm10"],
            "exon_bounds": [(0, 90, "chr1:1-90+"), (90, 180, "chr1:200-290+")],
            "seq_codons": np.zeros((2, 60), dtype=np.int32),
        }
        captured = {}

        def _fake_scan(seq_codons, min_len=35, min_lambda_star=8.0, species_names=None, exon_bounds=None, **kw):
            captured["species_names"] = species_names
            captured["exon_bounds"] = exon_bounds
            return []

        args = argparse.Namespace(
            exon_nuc="dummy.fa.gz",
            kgxref=None,
            min_len=35,
            min_bits=10.0,
            limit=1,
            top=10,
            out=None,
        )
        with (
            patch.object(cli, "iter_ucsc_exon_nuc_transcripts", return_value=iter([fake_rec])),
            patch.object(cli, "scan_alignment_all_frames", side_effect=_fake_scan),
        ):
            rc = cli._cmd_dual_scan(args)
        self.assertEqual(rc, 0)
        self.assertEqual(captured["species_names"], ["hg38", "mm10"])
        self.assertEqual(captured["exon_bounds"], [(0, 90, "chr1:1-90+"), (90, 180, "chr1:200-290+")])


if __name__ == "__main__":
    unittest.main(verbosity=2)
