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
    calculate_severity_score,
    count_mismatches,
    extract_match_data,
    identify_pam_sequence,
    matches_pam_pattern,
    rank_off_targets,
    score_alignment_results,
    score_off_target,
    score_pam_proximity,
    score_weighted_mismatches,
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


# ---------------------------------------------------------------------------
# WEEK 3, DAY 2 – TASK 1: PAM Proximity Scoring Tests
# ---------------------------------------------------------------------------


class TestPamProximityScoring:
    """Verify reusable PAM proximity scoring across positions, patterns, and invalid inputs."""

    def test_canonical_adjacent_pam_scores_one(self):
        res = score_pam_proximity(
            observed_pam="AGG",
            pam_sequence="NGG",
            alignment_start=0,
            alignment_end=20,
            pam_position=20,
            guide_length=20,
        )
        assert res["pam_valid"] is True
        assert res["pam_present"] is True
        assert res["pam_distance_bp"] == 0
        assert res["pam_score"] == 1.0
        assert res["is_validated_risk_score"] is False

    def test_different_pam_positions_reduce_score_with_distance(self):
        # Test exact position, +1 bp offset, +3 bp offset in genomic sequence
        genome = "ATGCAGGTAGG"  # protospacer 0..4 ("ATGC"), offset 0="AGGT" no, let's place CGG:
        # 0..4: ATGC, 4..7: AAA, 7..10: CGG (distance 3 from alignment_end=4)
        genome_d0 = "ATGCCGG"
        genome_d1 = "ATGCACGG"
        genome_d3 = "ATGCAAACGG"

        s0 = score_pam_proximity(
            genomic_sequence=genome_d0,
            alignment_start=0,
            alignment_end=4,
            guide_length=4,
            max_pam_search_distance=4,
        )
        s1 = score_pam_proximity(
            genomic_sequence=genome_d1,
            alignment_start=0,
            alignment_end=4,
            guide_length=4,
            max_pam_search_distance=4,
        )
        s3 = score_pam_proximity(
            genomic_sequence=genome_d3,
            alignment_start=0,
            alignment_end=4,
            guide_length=4,
            max_pam_search_distance=4,
        )

        assert s0["pam_score"] == 1.0
        assert s1["pam_distance_bp"] == 1
        assert s1["pam_score"] == pytest.approx(0.5, rel=1e-5)
        assert s3["pam_distance_bp"] == 3
        assert s3["pam_score"] == pytest.approx(0.25, rel=1e-5)
        assert s0["pam_score"] > s1["pam_score"] > s3["pam_score"]

    def test_explicit_pam_position_and_expected_position_conversion(self):
        res_exact = score_pam_proximity(pam_position=20, expected_pam_position=20)
        res_far = score_pam_proximity(pam_position=24, expected_pam_position=20, decay_rate=0.5)

        assert res_exact["pam_score"] == 1.0
        assert res_exact["pam_distance_bp"] == 0
        # 1 / (1 + 0.5 * 4) = 1 / 3
        assert res_far["pam_distance_bp"] == 4
        assert res_far["pam_score"] == pytest.approx(1.0 / 3.0, rel=1e-5)

    def test_configurable_pam_pattern_weights(self):
        weights = {"NGG": 1.0, "NAG": 0.25}

        ngg_res = score_pam_proximity(
            observed_pam="TGG",
            pam_pattern_weights=weights,
        )
        nag_res = score_pam_proximity(
            observed_pam="CAG",
            pam_pattern_weights=weights,
        )
        none_res = score_pam_proximity(
            observed_pam="TTT",
            pam_pattern_weights=weights,
        )

        assert ngg_res["pam_present"] is True
        assert ngg_res["matched_pattern"] == "NGG"
        assert ngg_res["pam_score"] == 1.0

        assert nag_res["pam_present"] is True
        assert nag_res["matched_pattern"] == "NAG"
        assert nag_res["pattern_weight"] == 0.25
        assert nag_res["pam_score"] == 0.25

        assert none_res["pam_present"] is False
        assert none_res["pam_score"] == 0.0

    def test_reuse_day1_calculate_pam_proximity_output(self):
        day1_info = calculate_pam_proximity(
            guide_length=4,
            mismatch_positions=[1],
            genomic_sequence="TTATGCAGGGG",
            alignment_start=2,
            alignment_end=6,
        )
        scored = score_pam_proximity(day1_info)
        assert scored["pam_present"] is True
        assert scored["pam_valid"] is True
        assert scored["matched_pam"] == "AGG"
        assert scored["pam_score"] == 1.0

    def test_invalid_and_missing_pam_handled_safely(self):
        # Missing PAM entirely
        res_none = score_pam_proximity(None)
        assert res_none["pam_score"] == 0.0

        # Invalid observed PAM
        res_bad_obs = score_pam_proximity(observed_pam="XGG")
        assert res_bad_obs["pam_valid"] is False
        assert res_bad_obs["pam_present"] is False
        assert res_bad_obs["pam_score"] == 0.0

        # Invalid PAM pattern string
        res_bad_pat = score_pam_proximity(observed_pam="AGG", pam_sequence="XYZ")
        assert res_bad_pat["pam_valid"] is False
        assert res_bad_pat["pam_score"] == 0.0

        # Negative PAM position
        res_neg_pos = score_pam_proximity(pam_position=-5, expected_pam_position=0)
        assert res_neg_pos["pam_valid"] is False
        assert res_neg_pos["pam_score"] == 0.0

        # Invalid numeric decay_rate raises ValueError
        with pytest.raises(ValueError, match="decay_rate"):
            score_pam_proximity(observed_pam="AGG", decay_rate=-0.5)


# ---------------------------------------------------------------------------
# WEEK 3, DAY 2 – TASK 2: Weighted Mismatch Scoring Tests
# ---------------------------------------------------------------------------


class TestWeightedMismatchScoring:
    """Verify weighted mismatch scoring across positions, weights, and reuse."""

    def test_identical_sequences_score_one_zero_penalty(self):
        res = score_weighted_mismatches("ATGCGATCGATCGATCGATC", "ATGCGATCGATCGATCGATC")
        assert res["mismatch_count"] == 0
        assert res["weighted_mismatch_penalty"] == 0.0
        assert res["normalized_penalty"] == 0.0
        assert res["weighted_mismatch_score"] == 1.0
        assert res["is_validated_risk_score"] is False

    def test_seed_mismatch_penalized_more_than_distal_mismatch(self):
        guide = "AAAAAAAAAAAAAAAAAAAA"       # 20 nt
        seed_mm = "AAAAAAAAAAAAAAAAAAAT"     # mismatch at pos 19 (1 nt from 3' PAM)
        distal_mm = "TAAAAAAAAAAAAAAAAAAA"   # mismatch at pos 0 (20 nt from 3' PAM)

        seed_res = score_weighted_mismatches(guide, seed_mm)
        distal_res = score_weighted_mismatches(guide, distal_mm)

        assert seed_res["mismatch_count"] == 1
        assert distal_res["mismatch_count"] == 1
        assert seed_res["weighted_mismatch_penalty"] > distal_res["weighted_mismatch_penalty"]
        assert seed_res["weighted_mismatch_score"] < distal_res["weighted_mismatch_score"]

    def test_closer_within_seed_has_higher_penalty_than_farther_in_seed(self):
        guide = "AAAAAAAAAAAAAAAAAAAA"
        pos19_mm = "AAAAAAAAAAAAAAAAAAAT"  # distance 1 from PAM
        pos10_mm = "AAAAAAAAAATAAAAAAAAA"  # distance 10 from PAM (still in 12-nt seed)

        r_close = score_weighted_mismatches(guide, pos19_mm)
        r_mid = score_weighted_mismatches(guide, pos10_mm)

        assert r_close["weighted_mismatch_penalty"] > r_mid["weighted_mismatch_penalty"]

    def test_5_prime_orientation_reverses_proximity_direction(self):
        guide = "AAAAAAAAAAAAAAAAAAAA"
        left_mm = "TAAAAAAAAAAAAAAAAAAA"   # pos 0 -> distance 1 for 5' PAM
        right_mm = "AAAAAAAAAAAAAAAAAAAT"  # pos 19 -> distance 20 for 5' PAM

        r_left = score_weighted_mismatches(guide, left_mm, pam_orientation="5_prime")
        r_right = score_weighted_mismatches(guide, right_mm, pam_orientation="5_prime")

        assert r_left["weighted_mismatch_penalty"] > r_right["weighted_mismatch_penalty"]

    def test_configurable_seed_and_distal_weights(self):
        r_pure = score_weighted_mismatches(
            guide_length=20,
            mismatch_positions=[0, 19],
            seed_weight=3.0,
            distal_weight=0.5,
            use_distance_weighting=False,
        )
        assert r_pure["weighted_mismatch_penalty"] == pytest.approx(3.5, rel=1e-6)
        assert r_pure["per_position_weights"][0]["region"] == "distal"
        assert r_pure["per_position_weights"][0]["weight"] == 0.5
        assert r_pure["per_position_weights"][1]["region"] == "seed"
        assert r_pure["per_position_weights"][1]["weight"] == 3.0

    def test_custom_position_weights_dict_and_sequence(self):
        r_dict = score_weighted_mismatches(
            "ATGC",
            "CCGA",  # mismatches at [0, 1, 3]
            position_weights={0: 0.1, 1: 0.2, 3: 1.5},
        )
        assert r_dict["mismatch_count"] == 3
        assert r_dict["weighted_mismatch_penalty"] == pytest.approx(1.8, rel=1e-6)

        r_seq = score_weighted_mismatches(
            "ATGC",
            "ACGC",  # mismatch at [1]
            position_weights=[0.5, 2.0, 1.0, 1.0],
        )
        assert r_seq["weighted_mismatch_penalty"] == pytest.approx(2.0, rel=1e-6)

    def test_reuses_day1_count_mismatches_output(self):
        day1_mm = count_mismatches("ATGCAA", "ACGC")  # unequal length: mismatches at [1, 4, 5]
        weighted = score_weighted_mismatches(mismatch_analysis=day1_mm)
        assert weighted["mismatch_count"] == 3
        assert weighted["mismatch_positions"] == [1, 4, 5]
        assert weighted["weighted_mismatch_penalty"] > 0.0

    def test_weighted_scoring_invalid_inputs_raise_value_error(self):
        with pytest.raises(ValueError, match="seed_weight"):
            score_weighted_mismatches("ATGC", "ACGC", seed_weight=-1.0)
        with pytest.raises(ValueError, match="distal_weight"):
            score_weighted_mismatches("ATGC", "ACGC", distal_weight=-0.2)
        with pytest.raises(ValueError, match="length"):
            score_weighted_mismatches("ATGC", "ACGC", position_weights=[1.0, 2.0])
        with pytest.raises(ValueError, match="pam_orientation"):
            score_weighted_mismatches("ATGC", "ACGC", pam_orientation="center")


# ---------------------------------------------------------------------------
# WEEK 3, DAY 2 – TASK 3: Off-Target Severity Ranking Tests
# ---------------------------------------------------------------------------


class TestOffTargetSeverityRanking:
    """Verify combined severity scoring, ranking order, tie-breaking, and missing-data safety."""

    def test_higher_severity_represents_greater_risk_descending_order(self):
        guide = "AAAAAAAAAAAAAAAAAAAA"
        # Candidate 1: exact match + canonical AGG PAM (highest risk)
        c_exact_pam = score_off_target(
            guide,
            AlignmentMatch(0, 20, guide, 0, []),
            observed_pam="AGG",
        )
        # Candidate 2: 1 distal mismatch + canonical AGG PAM
        c_distal_pam = score_off_target(
            guide,
            AlignmentMatch(0, 20, "TAAAAAAAAAAAAAAAAAAA", 1, [0]),
            observed_pam="AGG",
        )
        # Candidate 3: 1 seed mismatch + canonical AGG PAM
        c_seed_pam = score_off_target(
            guide,
            AlignmentMatch(0, 20, "AAAAAAAAAAAAAAAAAAAT", 1, [19]),
            observed_pam="AGG",
        )
        # Candidate 4: 3 seed mismatches + canonical AGG PAM
        c_multi_pam = score_off_target(
            guide,
            AlignmentMatch(0, 20, "AAAAAAAAAAAAAAAAATTT", 3, [17, 18, 19]),
            observed_pam="AGG",
        )
        # Candidate 5: exact match but NO PAM ("TTT")
        c_exact_no_pam = score_off_target(
            guide,
            AlignmentMatch(0, 20, guide, 0, []),
            observed_pam="TTT",
        )

        # Pass in intentionally scrambled order
        ranked = rank_off_targets(
            [c_exact_no_pam, c_seed_pam, c_multi_pam, c_exact_pam, c_distal_pam]
        )

        assert [r["rank"] for r in ranked] == [1, 2, 3, 4, 5]
        # Verify risk ordering: exact+PAM > distal+PAM > seed+PAM > multi+PAM > no-PAM
        assert ranked[0]["severity_score"] == 1.0
        assert ranked[0]["off_target_sequence"] == guide and ranked[0]["pam_present"] is True
        assert ranked[1]["mismatch_positions"] == [0]
        assert ranked[2]["mismatch_positions"] == [19]
        assert ranked[3]["mismatch_positions"] == [17, 18, 19]
        assert ranked[4]["pam_present"] is False
        assert all(r["risk_direction"] == "higher_is_greater_risk" for r in ranked)
        assert all(r["is_validated_risk_score"] is False for r in ranked)

    def test_ascending_sort_and_top_k(self):
        candidates = [
            {"id": "low", "pam_score": 0.0, "weighted_mismatch_score": 0.4},
            {"id": "high", "pam_score": 1.0, "weighted_mismatch_score": 0.9},
            {"id": "mid", "pam_score": 0.5, "weighted_mismatch_score": 0.7},
        ]
        top2 = rank_off_targets(candidates, top_k=2)
        assert [c["id"] for c in top2] == ["high", "mid"]
        assert [c["rank"] for c in top2] == [1, 2]

        asc = rank_off_targets(candidates, descending=False)
        assert [c["id"] for c in asc] == ["low", "mid", "high"]

    def test_missing_scoring_information_handled_safely(self):
        partial_candidates = [
            {"id": "complete", "pam_score": 1.0, "weighted_mismatch_score": 0.8},
            {"id": "missing_pam", "weighted_mismatch_score": 0.8},
            {"id": "missing_all"},
            {"id": "none_values", "pam_score": None, "weighted_mismatch_score": float("nan")},
            AlignmentMatch(start=0, end=4, matched_sequence="ACGC", mismatch_count=1, mismatch_positions=[1]),
        ]
        ranked = rank_off_targets(partial_candidates)
        assert len(ranked) == 5
        assert ranked[0]["id"] == "complete"
        assert ranked[0]["has_complete_scoring"] is True

        missing_all_entry = next(r for r in ranked if r.get("id") == "missing_all")
        assert missing_all_entry["severity_score"] == 0.0
        assert missing_all_entry["has_complete_scoring"] is False
        assert "pam_score" in missing_all_entry["missing_scoring_fields"]
        assert "weighted_mismatch_score" in missing_all_entry["missing_scoring_fields"]

        none_entry = next(r for r in ranked if r.get("id") == "none_values")
        assert none_entry["severity_score"] == 0.0
        assert none_entry["has_complete_scoring"] is False

    def test_rank_off_targets_does_not_mutate_input(self):
        orig = [{"id": "a", "pam_score": 1.0, "weighted_mismatch_score": 0.5}]
        ranked = rank_off_targets(orig)
        assert "rank" not in orig[0]
        assert "severity_score" not in orig[0]
        assert ranked[0]["rank"] == 1

    def test_calculate_severity_score_validation_and_empty_rank(self):
        assert rank_off_targets([]) == []

        with pytest.raises(ValueError, match="must be a list"):
            rank_off_targets("invalid")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="top_k"):
            rank_off_targets([], top_k=0)
        with pytest.raises(ValueError, match="positive"):
            calculate_severity_score({}, pam_weight=0.0, mismatch_weight=0.0)
        with pytest.raises(ValueError, match="pam_weight"):
            calculate_severity_score({}, pam_weight=-1.0)

    def test_score_alignment_results_with_rank_results_flag(self):
        # chr1 has two sites: pos 2 ("ATGC"+"AGG" -> 0 mm + PAM), pos 11 ("ACGC"+"TTT" -> 1 mm, no PAM)
        genome = "TTATGCAGGGTACGCATTTT"
        guide = "ATGC"
        matches = find_off_targets(genome, guide, max_mismatches=1)
        nested = [{"record_id": "chr1", "matches": matches}]

        ranked_records = score_alignment_results(
            guide,
            nested,
            genomic_sequences={"chr1": genome},
            seed_region_length=2,
            rank_results=True,
        )
        scored_matches = ranked_records[0]["scored_matches"]
        assert len(scored_matches) >= 2
        assert scored_matches[0]["rank"] == 1
        assert scored_matches[0]["mismatch_count"] == 0
        assert scored_matches[0]["pam_present"] is True
        assert scored_matches[0]["severity_score"] >= scored_matches[1]["severity_score"]
