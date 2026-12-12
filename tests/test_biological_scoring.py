"""Unit and integration tests for GeneWeaver biological scoring foundation (Week 3, Day 1)."""

import sys
from pathlib import Path

import pytest

# Ensure project root is on sys.path when running pytest directly
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.alignment_report import flatten_alignment_results
from src.biological_scoring import (
    DEFAULT_PAM_ORIENTATION,
    DEFAULT_PAM_SEQUENCE,
    DEFAULT_SEED_LENGTH,
    calculate_pam_proximity,
    count_mismatches,
    extract_match_data,
    identify_pam_sequence,
    matches_pam_pattern,
    score_alignment_results,
    score_off_target,
    validate_scoring_dna,
)
from src.cpu_alignment import find_off_targets, find_off_targets_in_records
from src.models import AlignmentMatch


# ---------------------------------------------------------------------------
# TASK 1 – Input Validation & Alignment Result Normalization
# ---------------------------------------------------------------------------


class TestInputValidationAndExtraction:
    """Validate DNA inputs and normalization of existing alignment result formats."""

    def test_validate_scoring_dna_valid_inputs(self):
        assert validate_scoring_dna("ATGC") == "ATGC"
        assert validate_scoring_dna("  atgc \n\t n ") == "ATGCN"

    def test_validate_scoring_dna_rejects_invalid_chars(self):
        with pytest.raises(ValueError, match="Invalid DNA character"):
            validate_scoring_dna("ATGCX")
        with pytest.raises(ValueError, match="Invalid DNA character"):
            validate_scoring_dna("AT12")

    def test_validate_scoring_dna_rejects_empty_and_non_string(self):
        with pytest.raises(ValueError, match="cannot be empty"):
            validate_scoring_dna("")
        with pytest.raises(ValueError, match="cannot be empty"):
            validate_scoring_dna("   \t\n  ")
        with pytest.raises(ValueError, match="must be a string"):
            validate_scoring_dna(None)
        with pytest.raises(ValueError, match="must be a string"):
            validate_scoring_dna(12345)

    def test_extract_match_data_from_alignment_match(self):
        match = AlignmentMatch(
            start=10,
            end=14,
            matched_sequence="acgt",
            mismatch_count=1,
            mismatch_positions=[2],
        )
        extracted = extract_match_data(match)
        assert extracted == {
            "matched_sequence": "ACGT",
            "start": 10,
            "end": 14,
            "mismatch_count": 1,
            "mismatch_positions": [2],
        }

    def test_extract_match_data_from_flat_dict_and_string(self):
        flat = {
            "record_id": "chr1",
            "start": 0,
            "end": 4,
            "matched_sequence": "ATGC",
            "mismatch_count": 0,
            "mismatch_positions": [],
        }
        assert extract_match_data(flat)["matched_sequence"] == "ATGC"
        assert extract_match_data("atgc") == {
            "matched_sequence": "ATGC",
            "start": None,
            "end": None,
            "mismatch_count": None,
            "mismatch_positions": None,
        }

    def test_extract_match_data_rejects_malformed_inputs(self):
        with pytest.raises(ValueError, match="Unsupported alignment_result type"):
            extract_match_data(42)  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="matched_sequence"):
            extract_match_data({"start": 0, "end": 4})

        bad_coords = AlignmentMatch(
            start=10,
            end=5,
            matched_sequence="ATGC",
            mismatch_count=0,
            mismatch_positions=[],
        )
        with pytest.raises(ValueError, match="cannot be less than start"):
            extract_match_data(bad_coords)

        bad_positions = AlignmentMatch(
            start=0,
            end=4,
            matched_sequence="ATGC",
            mismatch_count=1,
            mismatch_positions=[99],
        )
        with pytest.raises(ValueError, match="out of bounds"):
            extract_match_data(bad_positions)


# ---------------------------------------------------------------------------
# TASK 3 – Mismatch Counting for Off-Target Sequences
# ---------------------------------------------------------------------------


class TestCountMismatches:
    """Verify identical sequences, single/multiple mismatches, unequal lengths, and invalid inputs."""

    def test_identical_sequences(self):
        res = count_mismatches("ATGCGATCGATCGATCGATC", "ATGCGATCGATCGATCGATC")
        assert res["mismatch_count"] == 0
        assert res["mismatch_positions"] == []
        assert res["lengths_equal"] is True
        assert res["length_difference"] == 0
        assert res["overlap_mismatch_count"] == 0
        assert res["mismatch_ratio"] == 0.0
        assert res["identity_fraction"] == 1.0

    def test_identical_with_case_and_whitespace(self):
        res = count_mismatches("  atgc ", "A T\nG C")
        assert res["target_sequence"] == "ATGC"
        assert res["off_target_sequence"] == "ATGC"
        assert res["mismatch_count"] == 0
        assert res["mismatch_positions"] == []

    def test_single_mismatch(self):
        res = count_mismatches("ATGC", "ACGC")
        assert res["mismatch_count"] == 1
        assert res["mismatch_positions"] == [1]
        assert res["lengths_equal"] is True
        assert res["mismatch_ratio"] == 0.25
        assert res["identity_fraction"] == 0.75

    def test_multiple_mismatches(self):
        res = count_mismatches("ATGC", "CCGA")
        # 0: A!=C, 1: T!=C, 2: G==G, 3: C!=A
        assert res["mismatch_count"] == 3
        assert res["mismatch_positions"] == [0, 1, 3]
        assert res["overlap_mismatch_count"] == 3
        assert res["mismatch_ratio"] == 0.75
        assert res["identity_fraction"] == 0.25

    def test_ambiguous_n_consistent_with_alignment(self):
        # Identical N bases match; N vs canonical base is treated as a mismatch.
        assert count_mismatches("ATGC", "ATNC")["mismatch_count"] == 1
        assert count_mismatches("ATNC", "ATNC")["mismatch_count"] == 0

    def test_unequal_lengths_shorter_off_target(self):
        res = count_mismatches("ATGCAA", "ATGC")
        assert res["lengths_equal"] is False
        assert res["target_length"] == 6
        assert res["off_target_length"] == 4
        assert res["aligned_length"] == 4
        assert res["length_difference"] == 2
        assert res["overlap_mismatch_count"] == 0
        assert res["mismatch_positions"] == [4, 5]
        assert res["mismatch_count"] == 2

    def test_unequal_lengths_longer_off_target_with_overlap_mismatch(self):
        res = count_mismatches("ATGC", "ACGCAA")
        assert res["lengths_equal"] is False
        assert res["length_difference"] == 2
        assert res["overlap_mismatch_count"] == 1
        assert res["mismatch_positions"] == [1, 4, 5]
        assert res["mismatch_count"] == 3

    def test_unequal_lengths_overlap_only_mode(self):
        res = count_mismatches(
            "ATGCAA", "ACGC", count_trailing_as_mismatches=False
        )
        assert res["lengths_equal"] is False
        assert res["length_difference"] == 2
        assert res["overlap_mismatch_count"] == 1
        assert res["mismatch_positions"] == [1]
        assert res["mismatch_count"] == 1

    def test_invalid_inputs_raise_value_error(self):
        with pytest.raises(ValueError, match="Invalid DNA character"):
            count_mismatches("ATGC", "ATGX")
        with pytest.raises(ValueError, match="Invalid DNA character"):
            count_mismatches("ATGZ", "ATGC")
        with pytest.raises(ValueError, match="cannot be empty"):
            count_mismatches("", "ATGC")
        with pytest.raises(ValueError, match="cannot be empty"):
            count_mismatches("ATGC", "   ")
        with pytest.raises(ValueError, match="must be a string"):
            count_mismatches(None, "ATGC")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# TASK 2 – PAM Sequence Identification & Proximity Calculations
# ---------------------------------------------------------------------------


class TestPamIdentificationAndProximity:
    """Verify PAM pattern matching, genomic proximity, mismatch proximity, and safe handling."""

    def test_matches_pam_pattern_standard_ngg(self):
        for valid in ("AGG", "TGG", "CGG", "GGG", "NGG", " agg "):
            assert matches_pam_pattern(valid, "NGG") is True
        for non_match in ("AGA", "NAG", "ATG", "GG", "AGGG"):
            assert matches_pam_pattern(non_match, "NGG") is False

    def test_matches_pam_pattern_configurable_motif(self):
        assert matches_pam_pattern("CAG", "NAG") is True
        assert matches_pam_pattern("TTTA", "TTTN") is True
        assert matches_pam_pattern("TTGA", "TTTN") is False

    def test_matches_pam_pattern_handles_invalid_safely(self):
        assert matches_pam_pattern(None, "NGG") is False
        assert matches_pam_pattern("", "NGG") is False
        assert matches_pam_pattern("XGG", "NGG") is False
        assert matches_pam_pattern("AGG", None) is False
        assert matches_pam_pattern("AGG", "XYZ") is False

    def test_identify_pam_at_canonical_position(self):
        # 8-bp context: protospacer (0..4) + PAM "TGG" at index 5
        res = identify_pam_sequence("ATGCA" + "TGG", pam_sequence="NGG", expected_position=5)
        assert res["pam_present"] is True
        assert res["pam_valid"] is True
        assert res["matched_pam"] == "TGG"
        assert res["pam_position"] == 5
        assert res["distance_bp"] == 0
        assert res["motif_proximity_score"] == 1.0
        assert res["status"] == "pam_found_canonical"

    def test_identify_pam_with_search_window_offset(self):
        # Expected at index 4 ("AAC"), actual "CGG" starts at index 6 (offset = 2)
        context = "ATGCAACGG"
        res = identify_pam_sequence(
            context,
            pam_sequence="NGG",
            expected_position=4,
            max_search_distance=3,
        )
        assert res["pam_present"] is True
        assert res["matched_pam"] == "CGG"
        assert res["pam_position"] == 6
        assert res["distance_bp"] == 2
        assert res["motif_proximity_score"] == pytest.approx(1.0 / 3.0, rel=1e-5)
        assert res["status"] == "pam_found_offset"

    def test_identify_pam_missing_and_invalid_handled_safely(self):
        # Missing / invalid PAM pattern
        res_bad_pat = identify_pam_sequence("ATGCTGG", pam_sequence="XYZ")
        assert res_bad_pat["pam_present"] is False
        assert res_bad_pat["pam_valid"] is False
        assert res_bad_pat["motif_proximity_score"] == 0.0

        # Missing / invalid DNA context
        res_none_ctx = identify_pam_sequence(None, pam_sequence="NGG")
        assert res_none_ctx["pam_present"] is False
        assert res_none_ctx["pam_valid"] is False

        # Truncated contig boundary (window out of bounds)
        res_oob = identify_pam_sequence("ATGCA", pam_sequence="NGG", expected_position=4)
        assert res_oob["pam_present"] is False
        assert res_oob["pam_valid"] is False
        assert res_oob["status"] == "pam_window_out_of_bounds"

        # Invalid negative expected position
        res_neg = identify_pam_sequence("ATGCTGG", pam_sequence="NGG", expected_position=-1)
        assert res_neg["pam_present"] is False
        assert res_neg["pam_valid"] is False

    def test_calculate_pam_proximity_3_prime_seed_vs_distal(self):
        # 20-nt guide, 3' PAM (default), seed_region_length=12:
        # pos 19 -> distance 1 (seed), pos 8 -> distance 12 (seed), pos 0 -> distance 20 (distal)
        res = calculate_pam_proximity(
            guide_length=20,
            mismatch_positions=[0, 8, 19],
            pam_orientation="3_prime",
            seed_region_length=12,
        )
        assert res["distances_from_pam"] == [20, 12, 1]
        assert res["nearest_mismatch_distance"] == 1
        assert res["seed_mismatch_count"] == 2
        assert res["distal_mismatch_count"] == 1
        assert res["pam_valid"] is True
        assert 0.0 < res["mismatch_pam_proximity_score"] < 1.0

    def test_calculate_pam_proximity_5_prime_orientation(self):
        # 20-nt guide, 5' PAM (e.g., Cas12a): pos 0 -> distance 1 (seed)
        res = calculate_pam_proximity(
            guide_length=20,
            mismatch_positions=[0, 19],
            pam_sequence="TTTN",
            pam_orientation="5_prime",
            seed_region_length=8,
        )
        assert res["distances_from_pam"] == [1, 20]
        assert res["nearest_mismatch_distance"] == 1
        assert res["seed_mismatch_count"] == 1
        assert res["distal_mismatch_count"] == 1
        assert res["pam_pattern"] == "TTTN"

    def test_calculate_pam_proximity_with_genomic_context(self):
        # Genome has protospacer at [2:6] ("ATGC") immediately followed by PAM "AGG" at [6:9]
        genome = "TTATGCAGGGG"
        res = calculate_pam_proximity(
            guide_length=4,
            mismatch_positions=[3],
            genomic_sequence=genome,
            alignment_start=2,
            alignment_end=6,
            pam_sequence="NGG",
            pam_orientation="3_prime",
        )
        assert res["pam_present"] is True
        assert res["pam_valid"] is True
        assert res["matched_pam"] == "AGG"
        assert res["pam_position"] == 6
        assert res["pam_distance_bp"] == 0
        assert res["pam_proximity_score"] == 1.0

    def test_calculate_pam_proximity_with_explicit_observed_pam_offset(self):
        res = calculate_pam_proximity(
            guide_length=4,
            mismatch_positions=[],
            observed_pam="CGG",
            pam_sequence="NGG",
            pam_position=8,
            alignment_start=2,
            alignment_end=6,
            pam_orientation="3_prime",
        )
        assert res["pam_present"] is True
        assert res["pam_distance_bp"] == 2
        assert res["pam_proximity_score"] == pytest.approx(1.0 / 3.0, rel=1e-5)

    def test_calculate_pam_proximity_missing_or_invalid_pam_does_not_crash(self):
        # Missing PAM pattern
        res1 = calculate_pam_proximity(20, [18], pam_sequence=None)
        assert res1["pam_valid"] is False
        assert res1["pam_present"] is False
        assert res1["pam_proximity_score"] == 0.0

        # Invalid observed PAM
        res2 = calculate_pam_proximity(20, [18], observed_pam="XGG")
        assert res2["pam_valid"] is False
        assert res2["pam_present"] is False
        assert res2["pam_proximity_score"] == 0.0

        # Negative explicit pam_position handled safely
        res3 = calculate_pam_proximity(20, [18], pam_position=-3)
        assert res3["pam_valid"] is False
        assert res3["pam_present"] is False
        assert res3["pam_proximity_score"] == 0.0

    def test_calculate_pam_proximity_rejects_invalid_structural_args(self):
        with pytest.raises(ValueError, match="guide_length"):
            calculate_pam_proximity(0, [])
        with pytest.raises(ValueError, match="pam_orientation"):
            calculate_pam_proximity(10, [], pam_orientation="middle")
        with pytest.raises(ValueError, match="out of bounds"):
            calculate_pam_proximity(10, [10])
        with pytest.raises(ValueError, match="seed_region_length"):
            calculate_pam_proximity(10, [], seed_region_length=0)


# ---------------------------------------------------------------------------
# Integration with GeneWeaver Alignment Outputs
# ---------------------------------------------------------------------------


class TestAlignmentIntegration:
    """Verify compatibility with cpu_alignment and alignment_report outputs."""

    def test_score_off_target_with_alignment_match(self):
        genome = "TTATGCAGGTT"   # ATGC at 2..6, AGG at 6..9
        guide = "ATGC"
        matches = find_off_targets(genome, guide, max_mismatches=1)
        assert len(matches) == 1

        scored = score_off_target(
            guide,
            matches[0],
            genomic_sequence=genome,
            seed_region_length=2,
        )
        assert scored["mismatch_count"] == 0
        assert scored["mismatch_positions"] == []
        assert scored["pam_present"] is True
        assert scored["pam_analysis"]["matched_pam"] == "AGG"
        assert scored["pam_proximity_score"] == 1.0
        assert scored["is_validated_risk_score"] is False
        assert "not a scientifically validated" in scored["scoring_note"].lower()

    def test_score_alignment_results_nested_records(self):
        records = [
            {"record_id": "chr1", "sequence": "TTATGCAGGGG"},
            {"record_id": "chr2", "sequence": "TTACGCAAATT"},
        ]
        guide = "ATGC"
        align_results = find_off_targets_in_records(records, guide, max_mismatches=1)
        genome_map = {r["record_id"]: r["sequence"] for r in records}

        scored_records = score_alignment_results(
            guide,
            align_results,
            genomic_sequences=genome_map,
            seed_region_length=2,
        )
        assert len(scored_records) == 2
        assert scored_records[0]["record_id"] == "chr1"
        assert len(scored_records[0]["scored_matches"]) >= 1

        chr1_exact = next(
            m for m in scored_records[0]["scored_matches"] if m["start"] == 2
        )
        assert chr1_exact["mismatch_count"] == 0
        assert chr1_exact["pam_present"] is True

        assert scored_records[1]["record_id"] == "chr2"
        chr2_match = scored_records[1]["scored_matches"][0]
        assert chr2_match["mismatch_count"] == 1
        assert chr2_match["mismatch_positions"] == [1]
        assert chr2_match["pam_present"] is False  # AAA does not match NGG

    def test_score_alignment_results_flat_dict_format(self):
        nested = [
            {
                "record_id": "chr1",
                "matches": [
                    AlignmentMatch(
                        start=0,
                        end=4,
                        matched_sequence="ACGC",
                        mismatch_count=1,
                        mismatch_positions=[1],
                    )
                ],
            }
        ]
        flat = flatten_alignment_results(nested)
        scored = score_alignment_results("ATGC", flat)
        assert len(scored) == 1
        assert scored[0]["record_id"] == "chr1"
        assert scored[0]["mismatch_count"] == 1
        assert scored[0]["mismatch_positions"] == [1]

    def test_score_alignment_results_empty_and_invalid(self):
        assert score_alignment_results("ATGC", []) == []

        with pytest.raises(ValueError, match="must be a list"):
            score_alignment_results("ATGC", "not_a_list")  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="record_id"):
            score_alignment_results("ATGC", [{"matches": []}])
