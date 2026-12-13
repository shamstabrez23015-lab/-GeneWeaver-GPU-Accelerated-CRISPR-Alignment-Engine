"""Biological scoring foundation module for GeneWeaver.

Week 3, Day 1 – Biological Scoring Foundation

Provides modular, dashboard-independent functions for:
1. Input validation and alignment-result extraction compatible with GeneWeaver's
   existing ``AlignmentMatch`` and record-level result formats.
2. Configurable PAM (Protospacer Adjacent Motif) sequence identification and
   positional proximity calculation using the project's ``ATGCN`` DNA
   representation.
3. Nucleotide-level mismatch counting and positional comparison between target
   (guide) and off-target DNA sequences, handling unequal lengths safely.

Scientific Scope Notice
-----------------------
The functions in this module compute structural sequence-comparison features
(mismatch counts, mismatch coordinates, and PAM proximity metrics) intended as
building blocks for future severity ranking. Mismatch counting and PAM
proximity alone do **not** constitute an experimentally or clinically validated
biological off-target cleavage risk score.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

try:
    from src.config import VALID_DNA_BASES
    from src.models import AlignmentMatch
    from src.cpu_alignment import validate_dna_sequence as _base_validate_dna
except (ImportError, ModuleNotFoundError):
    from config import VALID_DNA_BASES
    from models import AlignmentMatch
    from cpu_alignment import validate_dna_sequence as _base_validate_dna


# ---------------------------------------------------------------------------
# Configurable biological defaults & assumptions
# ---------------------------------------------------------------------------

# Canonical Streptococcus pyogenes Cas9 (SpCas9) 3' PAM motif.
# In PAM pattern notation using GeneWeaver's ATGCN alphabet, 'N' acts as a
# wildcard matching any base in VALID_DNA_BASES.
DEFAULT_PAM_SEQUENCE: str = "NGG"

# Standard Cas9 places the PAM immediately 3' (downstream) of the protospacer.
# Cas12a / Cpf1 variants place the PAM immediately 5' (upstream) of the target.
DEFAULT_PAM_ORIENTATION: str = "3_prime"
VALID_PAM_ORIENTATIONS: frozenset[str] = frozenset({"3_prime", "5_prime"})

# Canonical SpCas9 PAM-proximal "seed" region length assumption (nucleotides).
# Mismatches within the 8–12 nt closest to the PAM are typically weighted more
# heavily by downstream CRISPR cleavage models than PAM-distal mismatches.
DEFAULT_SEED_LENGTH: int = 12

# Week 3, Day 2 configurable scoring defaults (heuristic ranking weights).
DEFAULT_SEED_MISMATCH_WEIGHT: float = 1.0
DEFAULT_DISTAL_MISMATCH_WEIGHT: float = 0.4
DEFAULT_PAM_DECAY_RATE: float = 1.0
DEFAULT_PAM_COMPONENT_WEIGHT: float = 0.55
DEFAULT_MISMATCH_COMPONENT_WEIGHT: float = 0.45

_DISCLAIMER_NOTE: str = (
    "Preliminary structural features only; mismatch counting and PAM proximity "
    "alone are not a scientifically validated biological risk score."
)


# ---------------------------------------------------------------------------
# TASK 1 – Input validation & alignment result normalization
# ---------------------------------------------------------------------------


def validate_scoring_dna(
    sequence: Any,
    *,
    field_name: str = "sequence",
    allow_empty: bool = False,
) -> str:
    """Validate and normalize a DNA sequence string for biological scoring.

    Reuses the project's whitespace-stripping, uppercasing, and ``ATGCN``
    base validation rules from ``cpu_alignment.validate_dna_sequence`` while
    enforcing string type checks and optional non-empty enforcement.

    Args:
        sequence: Raw DNA sequence input.
        field_name: Descriptive parameter name for error messages.
        allow_empty: If False (default), empty or whitespace-only sequences
            raise ``ValueError``.

    Returns:
        Cleaned uppercase DNA sequence containing only characters in
        ``VALID_DNA_BASES`` (``A, T, G, C, N``).

    Raises:
        ValueError: If ``sequence`` is not a string, contains invalid DNA
            characters, or is empty when ``allow_empty=False``.
    """
    if not isinstance(sequence, str):
        raise ValueError(
            f"{field_name} must be a string, got {type(sequence).__name__}."
        )

    cleaned = _base_validate_dna(sequence)

    if not allow_empty and not cleaned:
        raise ValueError(f"{field_name} cannot be empty.")

    return cleaned


def _validate_positive_int(value: Any, *, field_name: str) -> int:
    """Validate that a value is a strict positive integer (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(
            f"{field_name} must be a positive integer, got {value!r}."
        )
    return value


def _validate_non_negative_int(value: Any, *, field_name: str) -> int:
    """Validate that a value is a non-negative integer (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(
            f"{field_name} must be a non-negative integer, got {value!r}."
        )
    return value


def extract_match_data(alignment_result: AlignmentMatch | dict[str, Any] | str) -> dict[str, Any]:
    """Normalize supported off-target alignment representations into a standard dict.

    Supports:
    - ``AlignmentMatch`` dataclass instances (from CPU/CUDA alignment modules).
    - Flat match dictionaries (such as rows from ``flatten_alignment_results``)
      containing ``matched_sequence`` (or ``sequence`` / ``off_target_sequence``)
      and optional ``start``, ``end``, ``mismatch_count``, ``mismatch_positions``.
    - Raw DNA sequence strings representing an off-target site.

    Args:
        alignment_result: An ``AlignmentMatch``, match dictionary, or DNA string.

    Returns:
        Dictionary with keys ``matched_sequence``, ``start``, ``end``,
        ``mismatch_count``, and ``mismatch_positions``.

    Raises:
        ValueError: If ``alignment_result`` is malformed or contains invalid DNA
            or invalid coordinate metadata.
    """
    if isinstance(alignment_result, str):
        cleaned_seq = validate_scoring_dna(
            alignment_result, field_name="off_target_sequence"
        )
        return {
            "matched_sequence": cleaned_seq,
            "start": None,
            "end": None,
            "mismatch_count": None,
            "mismatch_positions": None,
        }

    if isinstance(alignment_result, AlignmentMatch):
        start = _validate_non_negative_int(alignment_result.start, field_name="match.start")
        end = _validate_non_negative_int(alignment_result.end, field_name="match.end")
        if end < start:
            raise ValueError(
                f"AlignmentMatch end ({end}) cannot be less than start ({start})."
            )
        cleaned_seq = validate_scoring_dna(
            alignment_result.matched_sequence, field_name="match.matched_sequence"
        )
        mismatch_count = _validate_non_negative_int(
            alignment_result.mismatch_count, field_name="match.mismatch_count"
        )
        positions = _validate_position_list(
            alignment_result.mismatch_positions,
            sequence_length=len(cleaned_seq),
            field_name="match.mismatch_positions",
        )
        return {
            "matched_sequence": cleaned_seq,
            "start": start,
            "end": end,
            "mismatch_count": mismatch_count,
            "mismatch_positions": positions,
        }

    if isinstance(alignment_result, dict):
        seq_raw = (
            alignment_result.get("matched_sequence")
            if "matched_sequence" in alignment_result
            else alignment_result.get("off_target_sequence", alignment_result.get("sequence"))
        )
        if seq_raw is None:
            raise ValueError(
                "Alignment match dictionary must contain 'matched_sequence' "
                "(or 'off_target_sequence' / 'sequence')."
            )
        cleaned_seq = validate_scoring_dna(seq_raw, field_name="matched_sequence")

        raw_start = alignment_result.get("start")
        raw_end = alignment_result.get("end")
        start = (
            _validate_non_negative_int(raw_start, field_name="start")
            if raw_start is not None
            else None
        )
        end = (
            _validate_non_negative_int(raw_end, field_name="end")
            if raw_end is not None
            else None
        )
        if start is not None and end is not None and end < start:
            raise ValueError(f"Match end ({end}) cannot be less than start ({start}).")

        raw_count = alignment_result.get("mismatch_count")
        mismatch_count = (
            _validate_non_negative_int(raw_count, field_name="mismatch_count")
            if raw_count is not None
            else None
        )

        raw_positions = alignment_result.get("mismatch_positions")
        positions = (
            _validate_position_list(
                raw_positions,
                sequence_length=len(cleaned_seq),
                field_name="mismatch_positions",
            )
            if raw_positions is not None
            else None
        )

        return {
            "matched_sequence": cleaned_seq,
            "start": start,
            "end": end,
            "mismatch_count": mismatch_count,
            "mismatch_positions": positions,
        }

    raise ValueError(
        f"Unsupported alignment_result type: expected AlignmentMatch, dict, or str, "
        f"got {type(alignment_result).__name__}."
    )


def _validate_position_list(
    positions: Any,
    *,
    sequence_length: int,
    field_name: str = "mismatch_positions",
) -> list[int]:
    """Validate an iterable of 0-based nucleotide positions within sequence bounds."""
    if isinstance(positions, (str, bytes)) or not isinstance(positions, Iterable):
        raise ValueError(
            f"{field_name} must be a list or iterable of integers, "
            f"got {type(positions).__name__}."
        )

    validated: list[int] = []
    for pos in positions:
        if isinstance(pos, bool) or not isinstance(pos, int):
            raise ValueError(
                f"{field_name} entries must be integers, got {type(pos).__name__}."
            )
        if pos < 0 or pos >= sequence_length:
            raise ValueError(
                f"{field_name} entry {pos} is out of bounds for sequence of "
                f"length {sequence_length}."
            )
        validated.append(pos)

    return validated


# ---------------------------------------------------------------------------
# TASK 3 – Mismatch counting for target vs off-target sequences
# ---------------------------------------------------------------------------


def count_mismatches(
    target_sequence: str,
    off_target_sequence: str,
    *,
    count_trailing_as_mismatches: bool = True,
) -> dict[str, Any]:
    """Compare a target (guide) DNA sequence against an off-target DNA sequence.

    Performs position-by-position nucleotide comparison using GeneWeaver's
    canonical ``ATGCN`` representation (consistent with ``cpu_alignment`` and
    ``cuda_alignment``: identical characters match; differing characters—
    including ``N`` vs ``A/T/G/C``—are counted as mismatches).

    Unequal Sequence Length Handling
    --------------------------------
    If the two sequences have different lengths, comparison never raises an
    ``IndexError``. The overlapping prefix ``[0, min_len)`` is compared base by
    base, and ``lengths_equal`` / ``length_difference`` are always reported:
    - When ``count_trailing_as_mismatches=True`` (default), unmatched trailing
      positions ``[min_len, max_len)`` are also recorded in
      ``mismatch_positions`` and included in ``mismatch_count`` so a truncated
      or extended sequence cannot appear to be an exact match.
    - When ``count_trailing_as_mismatches=False``, only overlapping positions
      are included in ``mismatch_count`` and ``mismatch_positions``, while
      length metadata still exposes the discrepancy.

    Args:
        target_sequence: Target / guide DNA sequence string.
        off_target_sequence: Candidate off-target DNA sequence string.
        count_trailing_as_mismatches: Whether unmatched positions beyond
            ``min(len(target), len(off_target))`` count as mismatches.

    Returns:
        Dictionary reusable by downstream severity-ranking stages containing:
        ``target_sequence``, ``off_target_sequence``, ``target_length``,
        ``off_target_length``, ``aligned_length``, ``lengths_equal``,
        ``length_difference``, ``overlap_mismatch_count``, ``mismatch_count``,
        ``mismatch_positions``, ``mismatch_ratio``, and ``identity_fraction``.

    Raises:
        ValueError: If either sequence is not a string, is empty after cleaning,
            or contains characters outside ``VALID_DNA_BASES``.
    """
    cleaned_target = validate_scoring_dna(target_sequence, field_name="target_sequence")
    cleaned_off_target = validate_scoring_dna(
        off_target_sequence, field_name="off_target_sequence"
    )

    target_len = len(cleaned_target)
    off_target_len = len(cleaned_off_target)
    aligned_len = min(target_len, off_target_len)
    max_len = max(target_len, off_target_len)
    length_diff = abs(target_len - off_target_len)

    mismatch_positions = [
        idx
        for idx in range(aligned_len)
        if cleaned_target[idx] != cleaned_off_target[idx]
    ]
    overlap_mismatches = len(mismatch_positions)

    if not count_trailing_as_mismatches:
        total_mismatches = overlap_mismatches
        denom = aligned_len
    else:
        if length_diff > 0:
            mismatch_positions.extend(range(aligned_len, max_len))
        total_mismatches = len(mismatch_positions)
        denom = max_len

    overlap_matches = aligned_len - overlap_mismatches
    mismatch_ratio = round(total_mismatches / denom, 6)
    identity_fraction = round(overlap_matches / denom, 6)

    return {
        "target_sequence": cleaned_target,
        "off_target_sequence": cleaned_off_target,
        "target_length": target_len,
        "off_target_length": off_target_len,
        "aligned_length": aligned_len,
        "lengths_equal": target_len == off_target_len,
        "length_difference": length_diff,
        "overlap_mismatch_count": overlap_mismatches,
        "mismatch_count": total_mismatches,
        "mismatch_positions": mismatch_positions,
        "mismatch_ratio": mismatch_ratio,
        "identity_fraction": identity_fraction,
    }


# ---------------------------------------------------------------------------
# TASK 2 – PAM sequence identification & proximity calculation
# ---------------------------------------------------------------------------


def _try_clean_dna_safe(sequence: Any) -> str | None:
    """Safely clean and validate a DNA string, returning None if invalid or empty."""
    if not isinstance(sequence, str):
        return None
    cleaned = "".join(sequence.split()).upper()
    if not cleaned:
        return None
    if set(cleaned) - VALID_DNA_BASES:
        return None
    return cleaned


def matches_pam_pattern(
    candidate_pam: Any,
    pam_pattern: Any = DEFAULT_PAM_SEQUENCE,
) -> bool:
    """Check whether a candidate DNA sequence matches a configurable PAM pattern.

    Biological Assumptions
    ----------------------
    - Uses GeneWeaver's existing ``ATGCN`` DNA representation.
    - Inside ``pam_pattern`` (e.g., ``"NGG"``), ``'N'`` acts as a wildcard
      matching any valid base in ``{A, T, G, C, N}``.
    - Concrete bases (``A``, ``T``, ``G``, ``C``) in ``pam_pattern`` require
      an exact base match in ``candidate_pam``; an ambiguous ``'N'`` in
      ``candidate_pam`` does **not** satisfy a concrete base like ``'G'``.
    - Missing, empty, length-mismatched, or invalid inputs return ``False``
      safely without raising exceptions.

    Args:
        candidate_pam: Observed genomic PAM sequence candidate.
        pam_pattern: Configurable PAM motif pattern (default: ``"NGG"``).

    Returns:
        True if ``candidate_pam`` matches ``pam_pattern``; False otherwise.
    """
    cleaned_candidate = _try_clean_dna_safe(candidate_pam)
    cleaned_pattern = _try_clean_dna_safe(pam_pattern)

    if cleaned_candidate is None or cleaned_pattern is None:
        return False

    if len(cleaned_candidate) != len(cleaned_pattern):
        return False

    for obs_base, pat_base in zip(cleaned_candidate, cleaned_pattern):
        if pat_base == "N":
            continue
        if obs_base != pat_base:
            return False

    return True


def identify_pam_sequence(
    dna_context: Any,
    *,
    pam_sequence: Any = DEFAULT_PAM_SEQUENCE,
    expected_position: int | None = 0,
    max_search_distance: int = 0,
) -> dict[str, Any]:
    """Identify a configurable PAM motif at or near an expected sequence position.

    Safely handles missing, empty, truncated, out-of-bounds, or invalid DNA/PAM
    inputs without raising unhandled exceptions.

    Args:
        dna_context: Genomic or flanking DNA sequence in which to search for PAM.
        pam_sequence: Configurable PAM motif pattern (default: ``"NGG"``).
        expected_position: 0-based start index in ``dna_context`` where the PAM
            is canonically expected (default: ``0``).
        max_search_distance: Maximum offset (in bases) around ``expected_position``
            to scan when searching for the nearest matching PAM (default: ``0``).

    Returns:
        Dictionary containing ``pam_present`` (bool), ``pam_valid`` (bool),
        ``matched_pam`` (str or None), ``pam_position`` (int or None),
        ``distance_bp`` (int or None), ``motif_proximity_score`` (float), and
        ``status`` (str).
    """
    if (
        isinstance(max_search_distance, bool)
        or not isinstance(max_search_distance, int)
        or max_search_distance < 0
    ):
        raise ValueError(
            f"max_search_distance must be a non-negative integer, "
            f"got {max_search_distance!r}."
        )

    cleaned_pattern = _try_clean_dna_safe(pam_sequence)
    if cleaned_pattern is None:
        return {
            "pam_present": False,
            "pam_valid": False,
            "pam_pattern": None,
            "matched_pam": None,
            "pam_position": None,
            "distance_bp": None,
            "motif_proximity_score": 0.0,
            "status": "invalid_or_missing_pam_pattern",
        }

    cleaned_context = _try_clean_dna_safe(dna_context)
    if cleaned_context is None:
        return {
            "pam_present": False,
            "pam_valid": False,
            "pam_pattern": cleaned_pattern,
            "matched_pam": None,
            "pam_position": None,
            "distance_bp": None,
            "motif_proximity_score": 0.0,
            "status": "invalid_or_missing_dna_context",
        }

    if (
        expected_position is None
        or isinstance(expected_position, bool)
        or not isinstance(expected_position, int)
        or expected_position < 0
    ):
        return {
            "pam_present": False,
            "pam_valid": False,
            "pam_pattern": cleaned_pattern,
            "matched_pam": None,
            "pam_position": None,
            "distance_bp": None,
            "motif_proximity_score": 0.0,
            "status": "invalid_or_missing_pam_position",
        }

    pam_len = len(cleaned_pattern)
    context_len = len(cleaned_context)

    # Check exact expected position first, then expand outward up to max_search_distance.
    best_pos: int | None = None
    best_dist: int | None = None
    in_bounds_checked = False

    offsets = [0]
    for d in range(1, max_search_distance + 1):
        offsets.append(d)
        offsets.append(-d)

    for offset in offsets:
        pos = expected_position + offset
        if pos < 0 or pos + pam_len > context_len:
            continue
        in_bounds_checked = True
        candidate = cleaned_context[pos : pos + pam_len]
        if matches_pam_pattern(candidate, cleaned_pattern):
            best_pos = pos
            best_dist = abs(offset)
            break

    if best_pos is not None and best_dist is not None:
        return {
            "pam_present": True,
            "pam_valid": True,
            "pam_pattern": cleaned_pattern,
            "matched_pam": cleaned_context[best_pos : best_pos + pam_len],
            "pam_position": best_pos,
            "distance_bp": best_dist,
            "motif_proximity_score": round(1.0 / (1.0 + best_dist), 6),
            "status": "pam_found_canonical" if best_dist == 0 else "pam_found_offset",
        }

    if not in_bounds_checked:
        return {
            "pam_present": False,
            "pam_valid": False,
            "pam_pattern": cleaned_pattern,
            "matched_pam": None,
            "pam_position": None,
            "distance_bp": None,
            "motif_proximity_score": 0.0,
            "status": "pam_window_out_of_bounds",
        }

    return {
        "pam_present": False,
        "pam_valid": True,
        "pam_pattern": cleaned_pattern,
        "matched_pam": None,
        "pam_position": None,
        "distance_bp": None,
        "motif_proximity_score": 0.0,
        "status": "pam_not_found",
    }


def calculate_pam_proximity(
    guide_length: int,
    mismatch_positions: Iterable[int] = (),
    *,
    pam_sequence: Any = DEFAULT_PAM_SEQUENCE,
    pam_orientation: str = DEFAULT_PAM_ORIENTATION,
    pam_position: int | None = None,
    observed_pam: Any = None,
    genomic_sequence: Any = None,
    alignment_start: int | None = None,
    alignment_end: int | None = None,
    seed_region_length: int = DEFAULT_SEED_LENGTH,
    max_pam_search_distance: int = 0,
) -> dict[str, Any]:
    """Calculate PAM sequence identification and proximity metrics for an alignment.

    Combines two complementary biological notions of PAM proximity:
    1. **Genomic PAM Motif Proximity** (when ``observed_pam`` or ``genomic_sequence``
       is supplied): checks whether the configured ``pam_sequence`` motif
       (default ``"NGG"``) is present at the canonical boundary (immediately 3'
       downstream for Cas9 or 5' upstream for Cas12a, or at an explicit
       ``pam_position``) or within ``max_pam_search_distance`` bases.
    2. **Mismatch-to-PAM Positional Proximity** (always computed from
       ``guide_length`` and ``mismatch_positions``): calculates each mismatch's
       1-based nucleotide distance from the PAM boundary, partitions mismatches
       into PAM-proximal **seed** mismatches (``distance <= seed_region_length``)
       vs PAM-distal mismatches, and computes a normalized proximity score.

    Biological Assumptions
    ----------------------
    - Default nuclease assumption: SpCas9 with a 3' ``"NGG"`` PAM immediately
      downstream of the protospacer (after index ``guide_length - 1``).
    - For ``"3_prime"`` orientation, nucleotide at index ``guide_length - 1`` is
      at distance ``1`` nt from the PAM; index ``0`` is at distance
      ``guide_length`` nt.
    - For ``"5_prime"`` orientation, index ``0`` is at distance ``1`` nt from
      the PAM; index ``guide_length - 1`` is at distance ``guide_length`` nt.
    - Default seed region assumption: ``12`` nt adjacent to the PAM.
    - Missing or invalid PAM information (``None``, empty string, non-DNA bases,
      out-of-bounds contig edges, or negative explicit PAM positions) is handled
      safely without raising exceptions; ``pam_valid`` is marked ``False`` and
      motif proximity defaults to ``0.0``.

    Args:
        guide_length: Length of the protospacer/guide sequence (positive int).
        mismatch_positions: 0-based mismatch indices within ``[0, guide_length)``.
        pam_sequence: Configurable PAM motif pattern (default: ``"NGG"``).
        pam_orientation: ``"3_prime"`` (default) or ``"5_prime"``.
        pam_position: Optional explicit 0-based PAM start position in
            ``genomic_sequence``.
        observed_pam: Optional explicit observed PAM string (e.g. ``"AGG"``).
        genomic_sequence: Optional full genomic sequence containing the match.
        alignment_start: Optional 0-based alignment start in ``genomic_sequence``.
        alignment_end: Optional 0-based exclusive alignment end in ``genomic_sequence``.
        seed_region_length: Length in bases of the PAM-proximal seed region.
        max_pam_search_distance: Optional search radius (in bp) around expected
            PAM position when scanning ``genomic_sequence``.

    Returns:
        Dictionary containing PAM validation/presence flags, motif proximity,
        mismatch distances from PAM, seed/distal mismatch counts, and notes.

    Raises:
        ValueError: If ``guide_length``, ``seed_region_length``,
            ``max_pam_search_distance``, ``pam_orientation``, or
            ``mismatch_positions`` fail structural validation.
    """
    validated_guide_len = _validate_positive_int(guide_length, field_name="guide_length")
    validated_seed_len = _validate_positive_int(
        seed_region_length, field_name="seed_region_length"
    )
    _validate_non_negative_int(
        max_pam_search_distance, field_name="max_pam_search_distance"
    )

    if not isinstance(pam_orientation, str) or pam_orientation not in VALID_PAM_ORIENTATIONS:
        raise ValueError(
            f"pam_orientation must be one of {sorted(VALID_PAM_ORIENTATIONS)}, "
            f"got {pam_orientation!r}."
        )

    validated_mismatches = _validate_position_list(
        list(mismatch_positions),
        sequence_length=validated_guide_len,
        field_name="mismatch_positions",
    )

    # --- 1. Mismatch-to-PAM positional distances ----------------------------
    if pam_orientation == "3_prime":
        distances_from_pam = [validated_guide_len - pos for pos in validated_mismatches]
    else:
        distances_from_pam = [pos + 1 for pos in validated_mismatches]

    seed_mismatches = sum(1 for d in distances_from_pam if d <= validated_seed_len)
    distal_mismatches = len(distances_from_pam) - seed_mismatches
    nearest_mismatch_dist = min(distances_from_pam) if distances_from_pam else None

    if distances_from_pam:
        # Linear proximity in (0, 1]: 1.0 when distance == 1 nt from PAM.
        per_mismatch_prox = [
            (validated_guide_len - d + 1) / validated_guide_len
            for d in distances_from_pam
        ]
        mismatch_pam_proximity_score = round(
            sum(per_mismatch_prox) / len(per_mismatch_prox), 6
        )
    else:
        mismatch_pam_proximity_score = 0.0

    # --- 2. PAM sequence identification & genomic proximity -----------------
    cleaned_pattern = _try_clean_dna_safe(pam_sequence)
    pam_present: bool | None = None
    pam_valid: bool = cleaned_pattern is not None
    matched_pam: str | None = None
    resolved_pam_pos: int | None = None
    pam_distance_bp: int | None = None
    pam_motif_proximity_score: float | None = None
    pam_status: str

    if not pam_valid:
        pam_present = False
        pam_motif_proximity_score = 0.0
        pam_status = "invalid_or_missing_pam_pattern"

    elif pam_position is not None and (
        isinstance(pam_position, bool) or not isinstance(pam_position, int) or pam_position < 0
    ):
        pam_valid = False
        pam_present = False
        pam_motif_proximity_score = 0.0
        pam_status = "invalid_pam_position"

    elif observed_pam is not None:
        cleaned_obs = _try_clean_dna_safe(observed_pam)
        if cleaned_obs is None or len(cleaned_obs) != len(cleaned_pattern):
            pam_valid = False
            pam_present = False
            pam_motif_proximity_score = 0.0
            pam_status = "invalid_or_truncated_observed_pam"
        else:
            is_match = matches_pam_pattern(cleaned_obs, cleaned_pattern)
            pam_present = is_match
            matched_pam = cleaned_obs if is_match else None
            resolved_pam_pos = pam_position
            if not is_match:
                pam_distance_bp = None
                pam_motif_proximity_score = 0.0
                pam_status = "pam_not_found"
            else:
                if (
                    pam_position is not None
                    and alignment_start is not None
                    and alignment_end is not None
                    and not isinstance(alignment_start, bool)
                    and not isinstance(alignment_end, bool)
                    and isinstance(alignment_start, int)
                    and isinstance(alignment_end, int)
                    and alignment_start >= 0
                    and alignment_end >= alignment_start
                ):
                    canonical_pos = (
                        alignment_end
                        if pam_orientation == "3_prime"
                        else alignment_start - len(cleaned_pattern)
                    )
                    pam_distance_bp = abs(pam_position - canonical_pos)
                else:
                    pam_distance_bp = 0
                pam_motif_proximity_score = round(1.0 / (1.0 + pam_distance_bp), 6)
                pam_status = (
                    "pam_found_canonical" if pam_distance_bp == 0 else "pam_found_offset"
                )

    elif genomic_sequence is not None:
        expected_pos: int | None = pam_position
        if expected_pos is None and alignment_start is not None and alignment_end is not None:
            if (
                isinstance(alignment_start, bool)
                or isinstance(alignment_end, bool)
                or not isinstance(alignment_start, int)
                or not isinstance(alignment_end, int)
                or alignment_start < 0
                or alignment_end < alignment_start
            ):
                expected_pos = None
            elif pam_orientation == "3_prime":
                expected_pos = alignment_end
            else:
                expected_pos = alignment_start - len(cleaned_pattern)

        if expected_pos is None or expected_pos < 0:
            pam_valid = False
            pam_present = False
            pam_motif_proximity_score = 0.0
            pam_status = "invalid_or_out_of_bounds_pam_position"
        else:
            id_result = identify_pam_sequence(
                genomic_sequence,
                pam_sequence=cleaned_pattern,
                expected_position=expected_pos,
                max_search_distance=max_pam_search_distance,
            )
            pam_valid = id_result["pam_valid"]
            pam_present = id_result["pam_present"]
            matched_pam = id_result["matched_pam"]
            resolved_pam_pos = id_result["pam_position"]
            pam_distance_bp = id_result["distance_bp"]
            pam_motif_proximity_score = id_result["motif_proximity_score"]
            pam_status = id_result["status"]

    else:
        # Only mismatch positions & configurable PAM metadata provided (no flanking DNA).
        resolved_pam_pos = pam_position
        pam_status = "pam_context_not_provided"

    # Combined summary proximity score:
    # - 0.0 when PAM config/observation is explicitly invalid or absent.
    # - Uses motif proximity when genomic/observed PAM was evaluated.
    # - Falls back to mismatch-to-PAM positional proximity when only alignment
    #   mismatch positions are evaluated.
    if not pam_valid or pam_present is False:
        summary_proximity = 0.0
    elif pam_motif_proximity_score is not None:
        summary_proximity = pam_motif_proximity_score
    else:
        summary_proximity = mismatch_pam_proximity_score

    return {
        "pam_pattern": cleaned_pattern,
        "pam_orientation": pam_orientation,
        "pam_position": resolved_pam_pos,
        "pam_valid": pam_valid,
        "pam_present": pam_present,
        "matched_pam": matched_pam,
        "pam_distance_bp": pam_distance_bp,
        "pam_motif_proximity_score": pam_motif_proximity_score,
        "mismatch_pam_proximity_score": mismatch_pam_proximity_score,
        "pam_proximity_score": summary_proximity,
        "distances_from_pam": distances_from_pam,
        "nearest_mismatch_distance": nearest_mismatch_dist,
        "seed_region_length": validated_seed_len,
        "seed_mismatch_count": seed_mismatches,
        "distal_mismatch_count": distal_mismatches,
        "pam_status": pam_status,
    }


def _validate_non_negative_float(value: Any, *, field_name: str) -> float:
    """Validate that a value is a finite non-negative float or int (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{field_name} must be a non-negative number, got {value!r}."
        )
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ValueError(
            f"{field_name} must be a finite non-negative number, got {value!r}."
        )
    return numeric


def _safe_extract_unit_score(value: Any) -> float | None:
    """Safely coerce a numeric score into [0.0, 1.0], returning None if invalid/missing."""
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        return None
    return max(0.0, min(1.0, numeric))


# ---------------------------------------------------------------------------
# WEEK 3, DAY 2 – TASK 1: PAM proximity scoring
# ---------------------------------------------------------------------------


def score_pam_proximity(
    pam_info: dict[str, Any] | None = None,
    *,
    pam_sequence: Any = DEFAULT_PAM_SEQUENCE,
    pam_pattern_weights: dict[str, float] | None = None,
    pam_orientation: str = DEFAULT_PAM_ORIENTATION,
    pam_position: int | None = None,
    expected_pam_position: int | None = None,
    observed_pam: Any = None,
    genomic_sequence: Any = None,
    alignment_start: int | None = None,
    alignment_end: int | None = None,
    guide_length: int | None = None,
    mismatch_positions: Iterable[int] = (),
    seed_region_length: int = DEFAULT_SEED_LENGTH,
    max_pam_search_distance: int = 0,
    decay_rate: float = DEFAULT_PAM_DECAY_RATE,
) -> dict[str, Any]:
    """Convert PAM sequence and position information into a reusable score in [0.0, 1.0].

    Reuses Day 1's :func:`calculate_pam_proximity`, :func:`identify_pam_sequence`,
    and :func:`matches_pam_pattern` without recreating underlying alignment/DNA logic.

    Scoring Methodology & Assumptions
    ---------------------------------
    - **Pattern weight**: When ``pam_pattern_weights`` (e.g. ``{"NGG": 1.0, "NAG": 0.25}``)
      is supplied, each candidate PAM is evaluated against all configured patterns and
      awarded the highest matching pattern efficiency weight. Otherwise ``pam_sequence``
      (default ``"NGG"``) is evaluated with weight ``1.0``.
    - **Position proximity decay**: Distance ``d`` (in base pairs) between the observed
      PAM start and its canonical/expected boundary converts into proximity via
      ``1.0 / (1.0 + decay_rate * d)``, yielding ``1.0`` at ``d == 0``.
    - **Combined PAM score**: ``pam_score = round(pattern_weight * position_proximity, 6)``
      in ``[0.0, 1.0]``, where **higher values indicate stronger / closer canonical PAM support**.
    - **Safe missing/invalid PAM handling**: Missing (``None``, ``""``), truncated,
      out-of-bounds, negative explicit positions, or invalid DNA characters do not raise
      exceptions; they return ``pam_score = 0.0``, ``pam_valid = False``, and an
      explicit diagnostic ``pam_status``.

    Args:
        pam_info: Optional pre-computed dictionary from :func:`calculate_pam_proximity`
            or :func:`identify_pam_sequence` (or partial PAM metadata dict).
        pam_sequence: Configurable default PAM motif pattern (default: ``"NGG"``).
        pam_pattern_weights: Optional mapping of ``{pattern: weight}`` where each
            weight is in ``[0.0, 1.0]``.
        pam_orientation: ``"3_prime"`` (default) or ``"5_prime"``.
        pam_position: Optional explicit 0-based PAM start position.
        expected_pam_position: Optional expected 0-based PAM start position when
            computing position-only distance without genomic sequence.
        observed_pam: Optional explicit observed PAM string.
        genomic_sequence: Optional genomic DNA context for PAM identification.
        alignment_start: Optional 0-based alignment start coordinate.
        alignment_end: Optional 0-based exclusive alignment end coordinate.
        guide_length: Optional protospacer length (positive int).
        mismatch_positions: Optional 0-based mismatch indices.
        seed_region_length: PAM-proximal seed length assumption (default: ``12``).
        max_pam_search_distance: Optional search radius around expected PAM position.
        decay_rate: Non-negative distance decay rate (default: ``1.0``).

    Returns:
        Dictionary containing ``pam_score`` (float in ``[0.0, 1.0]``),
        ``pam_valid`` (bool), ``pam_present`` (bool | None), ``matched_pam``,
        ``matched_pattern``, ``pattern_weight``, ``pam_distance_bp``,
        ``position_proximity``, ``pam_status``, ``is_validated_risk_score``,
        and ``scoring_note``.

    Raises:
        ValueError: If numeric configuration arguments (``decay_rate``,
            ``max_pam_search_distance``, ``pam_orientation``, or ``pam_pattern_weights``
            values) are structurally invalid.
    """
    validated_decay = _validate_non_negative_float(decay_rate, field_name="decay_rate")
    _validate_non_negative_int(max_pam_search_distance, field_name="max_pam_search_distance")
    if not isinstance(pam_orientation, str) or pam_orientation not in VALID_PAM_ORIENTATIONS:
        raise ValueError(
            f"pam_orientation must be one of {sorted(VALID_PAM_ORIENTATIONS)}, "
            f"got {pam_orientation!r}."
        )

    # Validate pam_pattern_weights config if provided.
    normalized_pattern_weights: dict[str, float] | None = None
    if pam_pattern_weights is not None:
        if not isinstance(pam_pattern_weights, dict) or not pam_pattern_weights:
            raise ValueError("pam_pattern_weights must be a non-empty dict mapping PAM pattern to weight.")
        normalized_pattern_weights = {}
        for raw_pat, raw_wt in pam_pattern_weights.items():
            wt = _validate_non_negative_float(raw_wt, field_name=f"pam_pattern_weights[{raw_pat!r}]")
            if wt > 1.0:
                raise ValueError(
                    f"pam_pattern_weights[{raw_pat!r}] must be <= 1.0, got {wt}."
                )
            cleaned_pat = _try_clean_dna_safe(raw_pat)
            if cleaned_pat is None:
                # Safely skip/mark invalid pattern string rather than crashing unless all invalid
                continue
            normalized_pattern_weights[cleaned_pat] = wt
        if not normalized_pattern_weights:
            return {
                "pam_score": 0.0,
                "pam_valid": False,
                "pam_present": False,
                "matched_pam": None,
                "matched_pattern": None,
                "pattern_weight": 0.0,
                "pam_distance_bp": None,
                "position_proximity": 0.0,
                "pam_orientation": pam_orientation,
                "pam_status": "invalid_or_missing_pam_pattern",
                "is_validated_risk_score": False,
                "scoring_note": _DISCLAIMER_NOTE,
            }

    # Path A: Convert an existing Day 1 PAM info dict into a reusable score.
    if pam_info is not None and observed_pam is None and genomic_sequence is None:
        if not isinstance(pam_info, dict):
            return {
                "pam_score": 0.0,
                "pam_valid": False,
                "pam_present": False,
                "matched_pam": None,
                "matched_pattern": None,
                "pattern_weight": 0.0,
                "pam_distance_bp": None,
                "position_proximity": 0.0,
                "pam_orientation": pam_orientation,
                "pam_status": "invalid_pam_info",
                "is_validated_risk_score": False,
                "scoring_note": _DISCLAIMER_NOTE,
            }

        pam_valid = pam_info.get("pam_valid")
        pam_present = pam_info.get("pam_present")
        matched_pam = pam_info.get("matched_pam")
        raw_dist = pam_info.get("pam_distance_bp", pam_info.get("distance_bp"))
        raw_motif_prox = pam_info.get(
            "pam_motif_proximity_score",
            pam_info.get("motif_proximity_score", pam_info.get("pam_proximity_score")),
        )

        if pam_valid is False or pam_present is False:
            return {
                "pam_score": 0.0,
                "pam_valid": bool(pam_valid) if pam_valid is not None else False,
                "pam_present": False,
                "matched_pam": None,
                "matched_pattern": pam_info.get("pam_pattern"),
                "pattern_weight": 0.0,
                "pam_distance_bp": None,
                "position_proximity": 0.0,
                "pam_orientation": pam_info.get("pam_orientation", pam_orientation),
                "pam_status": str(pam_info.get("pam_status", pam_info.get("status", "pam_absent_or_invalid"))),
                "is_validated_risk_score": False,
                "scoring_note": _DISCLAIMER_NOTE,
            }

        if raw_dist is not None and not isinstance(raw_dist, bool) and isinstance(raw_dist, int) and raw_dist >= 0:
            pos_prox = round(1.0 / (1.0 + validated_decay * raw_dist), 6)
            dist_out: int | None = raw_dist
        else:
            pos_prox_checked = _safe_extract_unit_score(raw_motif_prox)
            if pos_prox_checked is None:
                return {
                    "pam_score": 0.0,
                    "pam_valid": False if pam_present is None else bool(pam_valid),
                    "pam_present": pam_present,
                    "matched_pam": matched_pam,
                    "matched_pattern": pam_info.get("pam_pattern"),
                    "pattern_weight": 0.0,
                    "pam_distance_bp": None,
                    "position_proximity": 0.0,
                    "pam_orientation": pam_info.get("pam_orientation", pam_orientation),
                    "pam_status": str(pam_info.get("pam_status", "pam_information_missing")),
                    "is_validated_risk_score": False,
                    "scoring_note": _DISCLAIMER_NOTE,
                }
            pos_prox = round(pos_prox_checked, 6)
            dist_out = None

        matched_pattern = pam_info.get("pam_pattern")
        pat_weight = 1.0
        if normalized_pattern_weights is not None and matched_pam is not None:
            best_pat: str | None = None
            best_wt = -1.0
            for pat, wt in normalized_pattern_weights.items():
                if matches_pam_pattern(matched_pam, pat) and wt > best_wt:
                    best_wt = wt
                    best_pat = pat
            if best_pat is None:
                return {
                    "pam_score": 0.0,
                    "pam_valid": True,
                    "pam_present": False,
                    "matched_pam": None,
                    "matched_pattern": None,
                    "pattern_weight": 0.0,
                    "pam_distance_bp": None,
                    "position_proximity": 0.0,
                    "pam_orientation": pam_info.get("pam_orientation", pam_orientation),
                    "pam_status": "pam_not_found",
                    "is_validated_risk_score": False,
                    "scoring_note": _DISCLAIMER_NOTE,
                }
            matched_pattern = best_pat
            pat_weight = best_wt

        score_val = round(pat_weight * pos_prox, 6)
        return {
            "pam_score": score_val,
            "pam_valid": True if pam_valid is None else bool(pam_valid),
            "pam_present": pam_present,
            "matched_pam": matched_pam,
            "matched_pattern": matched_pattern,
            "pattern_weight": pat_weight,
            "pam_distance_bp": dist_out,
            "position_proximity": pos_prox,
            "pam_orientation": pam_info.get("pam_orientation", pam_orientation),
            "pam_status": str(pam_info.get("pam_status", "pam_scored")),
            "is_validated_risk_score": False,
            "scoring_note": _DISCLAIMER_NOTE,
        }

    # Path B: Multi-pattern evaluation over observed_pam / genomic_sequence.
    if normalized_pattern_weights is not None and (observed_pam is not None or genomic_sequence is not None):
        best_result: dict[str, Any] | None = None
        best_score = -1.0
        any_valid_pattern_checked = False
        last_fallback: dict[str, Any] | None = None

        for pat, wt in normalized_pattern_weights.items():
            single = score_pam_proximity(
                pam_sequence=pat,
                pam_orientation=pam_orientation,
                pam_position=pam_position,
                expected_pam_position=expected_pam_position,
                observed_pam=observed_pam,
                genomic_sequence=genomic_sequence,
                alignment_start=alignment_start,
                alignment_end=alignment_end,
                guide_length=guide_length,
                mismatch_positions=mismatch_positions,
                seed_region_length=seed_region_length,
                max_pam_search_distance=max_pam_search_distance,
                decay_rate=validated_decay,
            )
            if single["pam_valid"]:
                any_valid_pattern_checked = True
            weighted_score = round(wt * single["position_proximity"], 6) if single["pam_present"] else 0.0
            single["matched_pattern"] = pat if single["pam_present"] else None
            single["pattern_weight"] = wt if single["pam_present"] else 0.0
            single["pam_score"] = weighted_score
            last_fallback = single

            if single["pam_present"] and weighted_score > best_score:
                best_score = weighted_score
                best_result = single

        if best_result is not None:
            return best_result

        if last_fallback is not None:
            last_fallback["pam_valid"] = any_valid_pattern_checked
            return last_fallback

    # Path C: Position-only evaluation when explicit pam_position & expected_pam_position
    # are provided without observed_pam or genomic_sequence.
    if observed_pam is None and genomic_sequence is None and pam_position is not None:
        cleaned_pat = _try_clean_dna_safe(pam_sequence)
        if cleaned_pat is None:
            return {
                "pam_score": 0.0,
                "pam_valid": False,
                "pam_present": False,
                "matched_pam": None,
                "matched_pattern": None,
                "pattern_weight": 0.0,
                "pam_distance_bp": None,
                "position_proximity": 0.0,
                "pam_orientation": pam_orientation,
                "pam_status": "invalid_or_missing_pam_pattern",
                "is_validated_risk_score": False,
                "scoring_note": _DISCLAIMER_NOTE,
            }

        if isinstance(pam_position, bool) or not isinstance(pam_position, int) or pam_position < 0:
            return {
                "pam_score": 0.0,
                "pam_valid": False,
                "pam_present": False,
                "matched_pam": None,
                "matched_pattern": cleaned_pat,
                "pattern_weight": 0.0,
                "pam_distance_bp": None,
                "position_proximity": 0.0,
                "pam_orientation": pam_orientation,
                "pam_status": "invalid_pam_position",
                "is_validated_risk_score": False,
                "scoring_note": _DISCLAIMER_NOTE,
            }

        canonical_ref = expected_pam_position
        if canonical_ref is None and alignment_start is not None and alignment_end is not None:
            if (
                not isinstance(alignment_start, bool)
                and not isinstance(alignment_end, bool)
                and isinstance(alignment_start, int)
                and isinstance(alignment_end, int)
                and alignment_start >= 0
                and alignment_end >= alignment_start
            ):
                canonical_ref = (
                    alignment_end
                    if pam_orientation == "3_prime"
                    else alignment_start - len(cleaned_pat)
                )

        if canonical_ref is None or isinstance(canonical_ref, bool) or not isinstance(canonical_ref, int) or canonical_ref < 0:
            return {
                "pam_score": 0.0,
                "pam_valid": False,
                "pam_present": False,
                "matched_pam": None,
                "matched_pattern": cleaned_pat,
                "pattern_weight": 0.0,
                "pam_distance_bp": None,
                "position_proximity": 0.0,
                "pam_orientation": pam_orientation,
                "pam_status": "invalid_or_missing_expected_pam_position",
                "is_validated_risk_score": False,
                "scoring_note": _DISCLAIMER_NOTE,
            }

        dist_bp = abs(pam_position - canonical_ref)
        pos_prox = round(1.0 / (1.0 + validated_decay * dist_bp), 6)
        pat_weight = 1.0
        if normalized_pattern_weights is not None:
            pat_weight = normalized_pattern_weights.get(cleaned_pat, 1.0)
        return {
            "pam_score": round(pat_weight * pos_prox, 6),
            "pam_valid": True,
            "pam_present": None,  # Sequence bases not supplied; scored on position only
            "matched_pam": None,
            "matched_pattern": cleaned_pat,
            "pattern_weight": pat_weight,
            "pam_distance_bp": dist_bp,
            "position_proximity": pos_prox,
            "pam_orientation": pam_orientation,
            "pam_status": "pam_position_scored_canonical" if dist_bp == 0 else "pam_position_scored_offset",
            "is_validated_risk_score": False,
            "scoring_note": _DISCLAIMER_NOTE,
        }

    # Path D: Standard single-pattern evaluation reusing Day 1's calculate_pam_proximity.
    if observed_pam is None and genomic_sequence is None:
        return {
            "pam_score": 0.0,
            "pam_valid": False if _try_clean_dna_safe(pam_sequence) is None else True,
            "pam_present": None,
            "matched_pam": None,
            "matched_pattern": _try_clean_dna_safe(pam_sequence),
            "pattern_weight": 0.0,
            "pam_distance_bp": None,
            "position_proximity": 0.0,
            "pam_orientation": pam_orientation,
            "pam_status": "pam_information_missing",
            "is_validated_risk_score": False,
            "scoring_note": _DISCLAIMER_NOTE,
        }

    inferred_guide_len = guide_length if guide_length is not None else 20
    if (
        inferred_guide_len is None
        or isinstance(inferred_guide_len, bool)
        or not isinstance(inferred_guide_len, int)
        or inferred_guide_len < 1
    ):
        raise ValueError(f"guide_length must be a positive integer, got {inferred_guide_len!r}.")

    pam_calc = calculate_pam_proximity(
        guide_length=inferred_guide_len,
        mismatch_positions=mismatch_positions,
        pam_sequence=pam_sequence,
        pam_orientation=pam_orientation,
        pam_position=pam_position,
        observed_pam=observed_pam,
        genomic_sequence=genomic_sequence,
        alignment_start=alignment_start,
        alignment_end=alignment_end,
        seed_region_length=seed_region_length,
        max_pam_search_distance=max_pam_search_distance,
    )

    if not pam_calc["pam_valid"] or not pam_calc["pam_present"]:
        return {
            "pam_score": 0.0,
            "pam_valid": pam_calc["pam_valid"],
            "pam_present": pam_calc["pam_present"],
            "matched_pam": None,
            "matched_pattern": pam_calc["pam_pattern"],
            "pattern_weight": 0.0,
            "pam_distance_bp": None,
            "position_proximity": 0.0,
            "pam_orientation": pam_orientation,
            "pam_status": pam_calc["pam_status"],
            "is_validated_risk_score": False,
            "scoring_note": _DISCLAIMER_NOTE,
        }

    dist_bp = pam_calc["pam_distance_bp"] if pam_calc["pam_distance_bp"] is not None else 0
    pos_prox = round(1.0 / (1.0 + validated_decay * dist_bp), 6)
    return {
        "pam_score": pos_prox,
        "pam_valid": True,
        "pam_present": True,
        "matched_pam": pam_calc["matched_pam"],
        "matched_pattern": pam_calc["pam_pattern"],
        "pattern_weight": 1.0,
        "pam_distance_bp": dist_bp,
        "position_proximity": pos_prox,
        "pam_orientation": pam_orientation,
        "pam_status": pam_calc["pam_status"],
        "is_validated_risk_score": False,
        "scoring_note": _DISCLAIMER_NOTE,
    }


# ---------------------------------------------------------------------------
# WEEK 3, DAY 2 – TASK 2: Weighted mismatch scoring
# ---------------------------------------------------------------------------


def score_weighted_mismatches(
    target_sequence: str | None = None,
    off_target_sequence: str | None = None,
    *,
    mismatch_analysis: dict[str, Any] | None = None,
    alignment_result: AlignmentMatch | dict[str, Any] | None = None,
    guide_length: int | None = None,
    mismatch_positions: Iterable[int] | None = None,
    pam_orientation: str = DEFAULT_PAM_ORIENTATION,
    seed_region_length: int = DEFAULT_SEED_LENGTH,
    seed_weight: float = DEFAULT_SEED_MISMATCH_WEIGHT,
    distal_weight: float = DEFAULT_DISTAL_MISMATCH_WEIGHT,
    position_weights: dict[int, float] | Sequence[float] | None = None,
    use_distance_weighting: bool = True,
    count_trailing_as_mismatches: bool = True,
) -> dict[str, Any]:
    """Compute a position-weighted mismatch score separate from raw mismatch counting.

    Reuses Day 1's :func:`count_mismatches` when sequence strings or
    ``alignment_result`` are supplied, or operates directly on pre-computed
    ``mismatch_analysis`` / ``(guide_length, mismatch_positions)``.

    Weighting Assumptions
    ---------------------
    - **Seed vs Distal weighting**: Mismatches closer to the PAM (inside
      ``seed_region_length`` nt) disrupt CRISPR Cas9/Cas12a recognition more
      strongly than PAM-distal mismatches, so ``seed_weight >= distal_weight``
      by default (``1.0`` vs ``0.4``).
    - **Distance-aware scaling**: When ``use_distance_weighting=True`` (default)
      and no explicit per-position override is set in ``position_weights``,
      each mismatch's base region weight is scaled by
      ``1.0 - 0.5 * (distance_nt - 1) / max(1, guide_len - 1)``, ranging from
      ``1.0`` immediately adjacent to the PAM down to ``0.5`` at the most
      PAM-distal base.
    - **Score interpretation**:
      - ``weighted_mismatch_penalty`` (``>= 0.0``): sum of mismatch weights.
        Higher values indicate stronger sequence divergence.
      - ``weighted_mismatch_score`` (in ``[0.0, 1.0]``): ``1.0 - normalized_penalty``.
        ``1.0`` means zero mismatches (highest off-target sequence similarity);
        smaller values reflect heavier mismatch disruption.

    Args:
        target_sequence: Optional target/guide DNA sequence.
        off_target_sequence: Optional off-target DNA sequence.
        mismatch_analysis: Optional pre-computed dict from :func:`count_mismatches`.
        alignment_result: Optional ``AlignmentMatch`` or match dict (used with
            ``target_sequence`` if ``off_target_sequence`` is omitted).
        guide_length: Optional protospacer length when supplying ``mismatch_positions``.
        mismatch_positions: Optional 0-based mismatch indices.
        pam_orientation: ``"3_prime"`` (default) or ``"5_prime"``.
        seed_region_length: PAM-proximal seed region size in bases (default: ``12``).
        seed_weight: Non-negative penalty weight for seed mismatches.
        distal_weight: Non-negative penalty weight for distal mismatches.
        position_weights: Optional explicit weights per 0-based index (either a
            ``dict[int, float]`` or a sequence of length ``guide_length``).
        use_distance_weighting: Whether to scale region weights by distance from PAM.
        count_trailing_as_mismatches: Passed to :func:`count_mismatches` when
            sequence comparison is performed.

    Returns:
        Dictionary containing ``weighted_mismatch_score``,
        ``mismatch_retention_score``, ``weighted_mismatch_penalty``,
        ``normalized_penalty``, ``max_possible_penalty``, ``mismatch_count``,
        ``mismatch_positions``, ``per_position_weights``, and metadata.

    Raises:
        ValueError: If inputs, weights, or orientation are invalid.
    """
    if not isinstance(pam_orientation, str) or pam_orientation not in VALID_PAM_ORIENTATIONS:
        raise ValueError(
            f"pam_orientation must be one of {sorted(VALID_PAM_ORIENTATIONS)}, "
            f"got {pam_orientation!r}."
        )
    validated_seed_len = _validate_positive_int(
        seed_region_length, field_name="seed_region_length"
    )
    validated_seed_w = _validate_non_negative_float(seed_weight, field_name="seed_weight")
    validated_distal_w = _validate_non_negative_float(distal_weight, field_name="distal_weight")

    # Resolve mismatch positions and guide length from the supplied representation.
    resolved_count: int
    resolved_positions: list[int]
    resolved_guide_len: int

    if target_sequence is not None and (off_target_sequence is not None or alignment_result is not None):
        cleaned_target = validate_scoring_dna(target_sequence, field_name="target_sequence")
        if off_target_sequence is not None:
            resolved_off = off_target_sequence
        else:
            resolved_off = extract_match_data(alignment_result)["matched_sequence"]  # type: ignore[arg-type]
        counted = count_mismatches(
            cleaned_target,
            resolved_off,
            count_trailing_as_mismatches=count_trailing_as_mismatches,
        )
        resolved_guide_len = counted["target_length"]
        resolved_positions = list(counted["mismatch_positions"])
        resolved_count = counted["mismatch_count"]
    elif mismatch_analysis is not None:
        if not isinstance(mismatch_analysis, dict):
            raise ValueError("mismatch_analysis must be a dict.")
        if "mismatch_positions" not in mismatch_analysis or "target_length" not in mismatch_analysis:
            raise ValueError(
                "mismatch_analysis must contain 'target_length' and 'mismatch_positions'."
            )
        resolved_guide_len = _validate_positive_int(
            mismatch_analysis["target_length"], field_name="mismatch_analysis.target_length"
        )
        raw_pos = mismatch_analysis["mismatch_positions"]
        max_len = max(
            resolved_guide_len,
            int(mismatch_analysis.get("off_target_length", resolved_guide_len)),
        )
        resolved_positions = _validate_position_list(
            raw_pos, sequence_length=max_len, field_name="mismatch_positions"
        )
        resolved_count = len(resolved_positions)
    elif guide_length is not None and mismatch_positions is not None:
        resolved_guide_len = _validate_positive_int(guide_length, field_name="guide_length")
        resolved_positions = _validate_position_list(
            list(mismatch_positions),
            sequence_length=resolved_guide_len,
            field_name="mismatch_positions",
        )
        resolved_count = len(resolved_positions)
    else:
        raise ValueError(
            "Provide either (target_sequence and off_target_sequence/alignment_result), "
            "mismatch_analysis, or (guide_length and mismatch_positions)."
        )

    # Validate explicit position_weights if supplied.
    pos_weight_map: dict[int, float] = {}
    if position_weights is not None:
        if isinstance(position_weights, dict):
            for idx_key, wt_val in position_weights.items():
                if isinstance(idx_key, bool) or not isinstance(idx_key, int):
                    raise ValueError(
                        f"position_weights keys must be integer indices, got {idx_key!r}."
                    )
                if idx_key < 0 or idx_key >= resolved_guide_len:
                    raise ValueError(
                        f"position_weights key {idx_key} is out of bounds for guide length {resolved_guide_len}."
                    )
                pos_weight_map[idx_key] = _validate_non_negative_float(
                    wt_val, field_name=f"position_weights[{idx_key}]"
                )
        elif isinstance(position_weights, (list, tuple)) or (
            isinstance(position_weights, Sequence) and not isinstance(position_weights, (str, bytes))
        ):
            seq_weights = list(position_weights)
            if len(seq_weights) != resolved_guide_len:
                raise ValueError(
                    f"position_weights sequence length ({len(seq_weights)}) must match "
                    f"guide_length ({resolved_guide_len})."
                )
            for idx_key, wt_val in enumerate(seq_weights):
                pos_weight_map[idx_key] = _validate_non_negative_float(
                    wt_val, field_name=f"position_weights[{idx_key}]"
                )
        else:
            raise ValueError(
                "position_weights must be a dict[int, float] or sequence of floats."
            )

    def _weight_for_index(pos_idx: int) -> tuple[float, int | None, str]:
        if pos_idx >= resolved_guide_len:
            trailing_w = max(validated_seed_w, validated_distal_w)
            return trailing_w, None, "trailing"

        dist_nt = (
            resolved_guide_len - pos_idx
            if pam_orientation == "3_prime"
            else pos_idx + 1
        )
        region = "seed" if dist_nt <= validated_seed_len else "distal"

        if pos_idx in pos_weight_map:
            return pos_weight_map[pos_idx], dist_nt, region

        base_w = validated_seed_w if region == "seed" else validated_distal_w
        if use_distance_weighting:
            prox_scale = (
                1.0 - 0.5 * (dist_nt - 1) / (resolved_guide_len - 1)
                if resolved_guide_len > 1
                else 1.0
            )
            return round(base_w * prox_scale, 6), dist_nt, region
        return base_w, dist_nt, region

    per_position_details: list[dict[str, Any]] = []
    penalty_sum = 0.0
    for pos in resolved_positions:
        w, dist_nt, region = _weight_for_index(pos)
        penalty_sum += w
        per_position_details.append(
            {
                "position": pos,
                "distance_from_pam": dist_nt,
                "region": region,
                "weight": round(w, 6),
            }
        )

    # Compute normalization baseline across all guide positions (plus any trailing mismatches).
    max_penalty_baseline = sum(_weight_for_index(i)[0] for i in range(resolved_guide_len))
    extra_trailing = sum(
        _weight_for_index(pos)[0] for pos in resolved_positions if pos >= resolved_guide_len
    )
    total_possible_penalty = max_penalty_baseline + extra_trailing

    weighted_penalty = round(penalty_sum, 6)
    if total_possible_penalty > 0.0:
        normalized_penalty = round(min(1.0, weighted_penalty / total_possible_penalty), 6)
    else:
        normalized_penalty = 0.0

    retention_score = round(max(0.0, 1.0 - normalized_penalty), 6)

    return {
        "guide_length": resolved_guide_len,
        "mismatch_count": resolved_count,
        "mismatch_positions": resolved_positions,
        "per_position_weights": per_position_details,
        "weighted_mismatch_penalty": weighted_penalty,
        "max_possible_penalty": round(total_possible_penalty, 6),
        "normalized_penalty": normalized_penalty,
        "weighted_mismatch_score": retention_score,
        "mismatch_retention_score": retention_score,
        "pam_orientation": pam_orientation,
        "seed_region_length": validated_seed_len,
        "seed_weight": validated_seed_w,
        "distal_weight": validated_distal_w,
        "use_distance_weighting": bool(use_distance_weighting),
        "is_validated_risk_score": False,
        "scoring_note": _DISCLAIMER_NOTE,
    }


# ---------------------------------------------------------------------------
# WEEK 3, DAY 2 – TASK 3: Off-target severity ranking
# ---------------------------------------------------------------------------


def calculate_severity_score(
    candidate: dict[str, Any] | AlignmentMatch | None = None,
    *,
    pam_score: float | None = None,
    mismatch_retention_score: float | None = None,
    pam_weight: float = DEFAULT_PAM_COMPONENT_WEIGHT,
    mismatch_weight: float = DEFAULT_MISMATCH_COMPONENT_WEIGHT,
) -> dict[str, Any]:
    """Calculate a combined heuristic severity score in [0.0, 1.0] for one candidate.

    Risk Convention
    ---------------
    **Higher ``severity_score`` values represent GREATER potential off-target risk**
    (``1.0`` = exact sequence match with canonical adjacent PAM; ``0.0`` = missing
    scoring info or maximal disruption without a PAM). Lower values represent
    lower potential off-target risk.

    Safe Handling of Missing Scoring Information
    --------------------------------------------
    Never raises ``KeyError`` or ``TypeError`` on partial or empty candidate dicts.
    Missing, ``None``, or non-finite score components default conservatively to
    ``0.0`` and are listed in ``missing_scoring_fields``.

    Args:
        candidate: Optional scored candidate dict (from :func:`score_off_target` or
            custom dict) or ``AlignmentMatch``.
        pam_score: Optional explicit PAM score override in ``[0.0, 1.0]``.
        mismatch_retention_score: Optional explicit weighted mismatch score override
            in ``[0.0, 1.0]``.
        pam_weight: Relative weight for the PAM component (default: ``0.55``).
        mismatch_weight: Relative weight for the weighted mismatch component
            (default: ``0.45``).

    Returns:
        Dictionary with ``severity_score``, ``risk_direction``, ``pam_component``,
        ``mismatch_component``, ``missing_scoring_fields``,
        ``has_complete_scoring``, ``is_validated_risk_score``, and ``scoring_note``.

    Raises:
        ValueError: If weights are negative or both are zero.
    """
    w_pam = _validate_non_negative_float(pam_weight, field_name="pam_weight")
    w_mm = _validate_non_negative_float(mismatch_weight, field_name="mismatch_weight")
    total_w = w_pam + w_mm
    if total_w <= 0.0:
        raise ValueError("At least one of pam_weight or mismatch_weight must be positive.")

    norm_pam_w = w_pam / total_w
    norm_mm_w = w_mm / total_w

    missing_fields: list[str] = []

    # Normalize candidate dict safely.
    candidate_dict: dict[str, Any] = {}
    if isinstance(candidate, AlignmentMatch):
        candidate_dict = {
            "mismatch_count": candidate.mismatch_count,
            "mismatch_positions": list(candidate.mismatch_positions),
            "matched_sequence": candidate.matched_sequence,
        }
    elif isinstance(candidate, dict):
        candidate_dict = candidate
    elif candidate is not None:
        raise ValueError(
            f"candidate must be a dict, AlignmentMatch, or None, got {type(candidate).__name__}."
        )

    # Extract PAM component.
    resolved_pam: float | None = _safe_extract_unit_score(pam_score)
    if resolved_pam is None:
        pam_sub = candidate_dict.get("pam_scoring")
        if isinstance(pam_sub, dict):
            resolved_pam = _safe_extract_unit_score(pam_sub.get("pam_score"))
        if resolved_pam is None:
            resolved_pam = _safe_extract_unit_score(candidate_dict.get("pam_score"))
        if resolved_pam is None:
            pam_analysis = candidate_dict.get("pam_analysis")
            if isinstance(pam_analysis, dict) and pam_analysis.get("pam_present") is not None:
                resolved_pam = _safe_extract_unit_score(
                    pam_analysis.get("pam_motif_proximity_score", pam_analysis.get("pam_proximity_score"))
                )
        if resolved_pam is None and candidate_dict.get("pam_present") is not None:
            resolved_pam = _safe_extract_unit_score(candidate_dict.get("pam_proximity_score"))

    if resolved_pam is None:
        missing_fields.append("pam_score")
        pam_component = 0.0
    else:
        pam_component = resolved_pam

    # Extract weighted mismatch retention component.
    resolved_mm: float | None = _safe_extract_unit_score(mismatch_retention_score)
    if resolved_mm is None:
        mm_weighted_sub = candidate_dict.get("weighted_mismatch_analysis")
        if isinstance(mm_weighted_sub, dict):
            resolved_mm = _safe_extract_unit_score(mm_weighted_sub.get("weighted_mismatch_score"))
        if resolved_mm is None:
            resolved_mm = _safe_extract_unit_score(
                candidate_dict.get("weighted_mismatch_score", candidate_dict.get("mismatch_retention_score"))
            )
        if resolved_mm is None:
            mm_analysis = candidate_dict.get("mismatch_analysis")
            if isinstance(mm_analysis, dict):
                resolved_mm = _safe_extract_unit_score(mm_analysis.get("identity_fraction"))
        if resolved_mm is None:
            raw_mm_count = candidate_dict.get("mismatch_count")
            if (
                raw_mm_count is not None
                and not isinstance(raw_mm_count, bool)
                and isinstance(raw_mm_count, (int, float))
                and math.isfinite(float(raw_mm_count))
                and float(raw_mm_count) >= 0.0
            ):
                resolved_mm = round(1.0 / (1.0 + float(raw_mm_count)), 6)

    if resolved_mm is None:
        missing_fields.append("weighted_mismatch_score")
        mm_component = 0.0
    else:
        mm_component = resolved_mm

    severity = round(norm_pam_w * pam_component + norm_mm_w * mm_component, 6)

    return {
        "severity_score": severity,
        "risk_direction": "higher_is_greater_risk",
        "pam_component": round(pam_component, 6),
        "mismatch_component": round(mm_component, 6),
        "pam_weight": round(norm_pam_w, 6),
        "mismatch_weight": round(norm_mm_w, 6),
        "missing_scoring_fields": missing_fields,
        "has_complete_scoring": len(missing_fields) == 0,
        "is_validated_risk_score": False,
        "scoring_note": _DISCLAIMER_NOTE,
    }


def rank_off_targets(
    candidates: list[dict[str, Any] | AlignmentMatch],
    *,
    pam_weight: float = DEFAULT_PAM_COMPONENT_WEIGHT,
    mismatch_weight: float = DEFAULT_MISMATCH_COMPONENT_WEIGHT,
    descending: bool = True,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Rank off-target candidates by combined PAM and weighted mismatch severity score.

    Risk Ordering Convention
    -----------------------
    By default (``descending=True``), candidates are ordered from **highest**
    ``severity_score`` (greatest potential off-target risk, ``rank = 1``) to
    **lowest** ``severity_score`` (lowest potential risk). Set
    ``descending=False`` to sort lowest-to-highest while still attaching
    ``risk_direction = "higher_is_greater_risk"``.

    This function is dashboard-independent, never mutates the caller's candidate
    objects, and handles missing or partial scoring fields safely.

    Args:
        candidates: List of scored candidate dictionaries (e.g., from
            :func:`score_off_target` or :func:`score_alignment_results`) or
            ``AlignmentMatch`` objects.
        pam_weight: Weight assigned to the PAM proximity component.
        mismatch_weight: Weight assigned to the weighted mismatch component.
        descending: If True (default), sort highest risk first (rank 1 = highest).
        top_k: Optional positive integer limiting the returned ranked list.

    Returns:
        New list of candidate dictionaries sorted by calculated score, each
        containing ``rank``, ``severity_score``, ``risk_direction``,
        ``missing_scoring_fields``, ``has_complete_scoring``, and
        ``is_validated_risk_score``.

    Raises:
        ValueError: If ``candidates`` is not a list, weights are invalid,
            ``top_k`` is not a positive integer, or an entry is neither a
            ``dict`` nor an ``AlignmentMatch``.
    """
    if not isinstance(candidates, list):
        raise ValueError(
            f"candidates must be a list, got {type(candidates).__name__}."
        )

    if top_k is not None:
        _validate_positive_int(top_k, field_name="top_k")

    # Always validate weights even when candidates is empty.
    _validate_non_negative_float(pam_weight, field_name="pam_weight")
    _validate_non_negative_float(mismatch_weight, field_name="mismatch_weight")
    if pam_weight + mismatch_weight <= 0.0:
        raise ValueError("At least one of pam_weight or mismatch_weight must be positive.")

    if not candidates:
        return []

    enriched: list[tuple[int, dict[str, Any]]] = []
    for idx, item in enumerate(candidates):
        if isinstance(item, AlignmentMatch):
            base_copy: dict[str, Any] = {
                "start": item.start,
                "end": item.end,
                "matched_sequence": item.matched_sequence,
                "mismatch_count": item.mismatch_count,
                "mismatch_positions": list(item.mismatch_positions),
            }
        elif isinstance(item, dict):
            base_copy = dict(item)
        else:
            raise ValueError(
                f"Each candidate must be a dict or AlignmentMatch, got {type(item).__name__}."
            )

        sev = calculate_severity_score(
            base_copy,
            pam_weight=pam_weight,
            mismatch_weight=mismatch_weight,
        )
        base_copy.update(
            {
                "severity_score": sev["severity_score"],
                "risk_direction": sev["risk_direction"],
                "pam_component": sev["pam_component"],
                "mismatch_component": sev["mismatch_component"],
                "missing_scoring_fields": sev["missing_scoring_fields"],
                "has_complete_scoring": sev["has_complete_scoring"],
                "is_validated_risk_score": False,
                "scoring_note": _DISCLAIMER_NOTE,
            }
        )
        enriched.append((idx, base_copy))

    def _sort_key(pair: tuple[int, dict[str, Any]]) -> tuple[float, int, float, int]:
        orig_idx, entry = pair
        sev_val = float(entry["severity_score"])
        raw_mm = entry.get("mismatch_count")
        mm_tie = (
            int(raw_mm)
            if (raw_mm is not None and not isinstance(raw_mm, bool) and isinstance(raw_mm, (int, float)))
            else 10**9
        )
        pam_tie = float(entry["pam_component"])
        if descending:
            return (-sev_val, mm_tie, -pam_tie, orig_idx)
        return (sev_val, -mm_tie, pam_tie, orig_idx)

    enriched.sort(key=_sort_key)

    ranked: list[dict[str, Any]] = []
    for rank_num, (_, entry) in enumerate(enriched, start=1):
        entry["rank"] = rank_num
        ranked.append(entry)

    if top_k is not None:
        return ranked[:top_k]

    return ranked


# ---------------------------------------------------------------------------
# TASK 1 (cont.) – Dashboard-independent biological scoring entry points
# ---------------------------------------------------------------------------


def score_off_target(
    target_sequence: str,
    alignment_result: AlignmentMatch | dict[str, Any] | str,
    *,
    genomic_sequence: Any = None,
    observed_pam: Any = None,
    pam_sequence: Any = DEFAULT_PAM_SEQUENCE,
    pam_pattern_weights: dict[str, float] | None = None,
    pam_orientation: str = DEFAULT_PAM_ORIENTATION,
    pam_position: int | None = None,
    seed_region_length: int = DEFAULT_SEED_LENGTH,
    max_pam_search_distance: int = 0,
    pam_decay_rate: float = DEFAULT_PAM_DECAY_RATE,
    seed_weight: float = DEFAULT_SEED_MISMATCH_WEIGHT,
    distal_weight: float = DEFAULT_DISTAL_MISMATCH_WEIGHT,
    position_weights: dict[int, float] | Sequence[float] | None = None,
    use_distance_weighting: bool = True,
    pam_component_weight: float = DEFAULT_PAM_COMPONENT_WEIGHT,
    mismatch_component_weight: float = DEFAULT_MISMATCH_COMPONENT_WEIGHT,
    count_trailing_as_mismatches: bool = True,
) -> dict[str, Any]:
    """Evaluate foundational and Day 2 biological scoring features for one off-target match.

    Combines Day 1 mismatch analysis (:func:`count_mismatches`) and PAM proximity
    analysis (:func:`calculate_pam_proximity`) with Day 2 PAM scoring
    (:func:`score_pam_proximity`), weighted mismatch scoring
    (:func:`score_weighted_mismatches`), and combined severity scoring
    (:func:`calculate_severity_score`).

    Args:
        target_sequence: Reference CRISPR guide / target DNA sequence.
        alignment_result: An ``AlignmentMatch``, flat match ``dict``, or
            off-target DNA string.
        genomic_sequence: Optional full genomic DNA string for PAM lookup.
        observed_pam: Optional explicit observed PAM sequence string.
        pam_sequence: Configurable PAM motif pattern (default: ``"NGG"``).
        pam_pattern_weights: Optional mapping of PAM pattern to efficiency weight.
        pam_orientation: ``"3_prime"`` (default) or ``"5_prime"``.
        pam_position: Optional explicit 0-based PAM start position.
        seed_region_length: PAM-proximal seed length assumption (default: ``12``).
        max_pam_search_distance: Optional search window around expected PAM.
        pam_decay_rate: Non-negative distance decay rate for PAM proximity scoring.
        seed_weight: Mismatch penalty weight inside the seed region.
        distal_weight: Mismatch penalty weight outside the seed region.
        position_weights: Optional per-position mismatch penalty weights.
        use_distance_weighting: Whether to scale mismatch weights by PAM distance.
        pam_component_weight: Weight of PAM component in severity score.
        mismatch_component_weight: Weight of weighted mismatch score in severity score.
        count_trailing_as_mismatches: Whether length differences count as
            mismatches when target and off-target lengths differ.

    Returns:
        Dictionary of structural mismatch, weighted mismatch, PAM proximity,
        and heuristic severity features.

    Raises:
        ValueError: If ``target_sequence``, ``alignment_result``, or scoring
            weights are invalid.
    """
    cleaned_target = validate_scoring_dna(target_sequence, field_name="target_sequence")
    match_data = extract_match_data(alignment_result)
    off_target_seq = match_data["matched_sequence"]

    mismatch_analysis = count_mismatches(
        cleaned_target,
        off_target_seq,
        count_trailing_as_mismatches=count_trailing_as_mismatches,
    )

    # For PAM positional proximity within the aligned window, clamp positions to
    # the aligned/guide span so unequal sequence comparisons remain safe.
    guide_len = len(cleaned_target)
    in_bounds_mismatches = [
        pos for pos in mismatch_analysis["mismatch_positions"] if pos < guide_len
    ]

    pam_analysis = calculate_pam_proximity(
        guide_length=guide_len,
        mismatch_positions=in_bounds_mismatches,
        pam_sequence=pam_sequence,
        pam_orientation=pam_orientation,
        pam_position=pam_position,
        observed_pam=observed_pam,
        genomic_sequence=genomic_sequence,
        alignment_start=match_data["start"],
        alignment_end=match_data["end"],
        seed_region_length=seed_region_length,
        max_pam_search_distance=max_pam_search_distance,
    )

    if pam_pattern_weights is not None and (observed_pam is not None or genomic_sequence is not None):
        pam_scoring = score_pam_proximity(
            pam_sequence=pam_sequence,
            pam_pattern_weights=pam_pattern_weights,
            pam_orientation=pam_orientation,
            pam_position=pam_position,
            observed_pam=observed_pam,
            genomic_sequence=genomic_sequence,
            alignment_start=match_data["start"],
            alignment_end=match_data["end"],
            guide_length=guide_len,
            mismatch_positions=in_bounds_mismatches,
            seed_region_length=seed_region_length,
            max_pam_search_distance=max_pam_search_distance,
            decay_rate=pam_decay_rate,
        )
    else:
        pam_scoring = score_pam_proximity(
            pam_analysis,
            pam_pattern_weights=pam_pattern_weights,
            pam_orientation=pam_orientation,
            decay_rate=pam_decay_rate,
        )

    weighted_mismatch_analysis = score_weighted_mismatches(
        mismatch_analysis=mismatch_analysis,
        pam_orientation=pam_orientation,
        seed_region_length=seed_region_length,
        seed_weight=seed_weight,
        distal_weight=distal_weight,
        position_weights=position_weights,
        use_distance_weighting=use_distance_weighting,
    )

    severity = calculate_severity_score(
        pam_score=pam_scoring["pam_score"] if pam_scoring["pam_present"] is not None else None,
        mismatch_retention_score=weighted_mismatch_analysis["weighted_mismatch_score"],
        pam_weight=pam_component_weight,
        mismatch_weight=mismatch_component_weight,
    )

    return {
        "target_sequence": cleaned_target,
        "off_target_sequence": off_target_seq,
        "start": match_data["start"],
        "end": match_data["end"],
        "mismatch_count": mismatch_analysis["mismatch_count"],
        "mismatch_positions": mismatch_analysis["mismatch_positions"],
        "lengths_equal": mismatch_analysis["lengths_equal"],
        "pam_present": pam_scoring["pam_present"],
        "pam_valid": pam_scoring["pam_valid"],
        "pam_proximity_score": pam_analysis["pam_proximity_score"],
        "pam_score": pam_scoring["pam_score"],
        "seed_mismatch_count": pam_analysis["seed_mismatch_count"],
        "distal_mismatch_count": pam_analysis["distal_mismatch_count"],
        "weighted_mismatch_penalty": weighted_mismatch_analysis["weighted_mismatch_penalty"],
        "weighted_mismatch_score": weighted_mismatch_analysis["weighted_mismatch_score"],
        "severity_score": severity["severity_score"],
        "risk_direction": severity["risk_direction"],
        "mismatch_analysis": mismatch_analysis,
        "pam_analysis": pam_analysis,
        "pam_scoring": pam_scoring,
        "weighted_mismatch_analysis": weighted_mismatch_analysis,
        "is_validated_risk_score": False,
        "scoring_note": _DISCLAIMER_NOTE,
    }


def score_alignment_results(
    target_sequence: str,
    alignment_results: list[Any],
    *,
    genomic_sequences: dict[str, str] | None = None,
    pam_sequence: Any = DEFAULT_PAM_SEQUENCE,
    pam_pattern_weights: dict[str, float] | None = None,
    pam_orientation: str = DEFAULT_PAM_ORIENTATION,
    seed_region_length: int = DEFAULT_SEED_LENGTH,
    max_pam_search_distance: int = 0,
    pam_decay_rate: float = DEFAULT_PAM_DECAY_RATE,
    seed_weight: float = DEFAULT_SEED_MISMATCH_WEIGHT,
    distal_weight: float = DEFAULT_DISTAL_MISMATCH_WEIGHT,
    position_weights: dict[int, float] | Sequence[float] | None = None,
    use_distance_weighting: bool = True,
    pam_component_weight: float = DEFAULT_PAM_COMPONENT_WEIGHT,
    mismatch_component_weight: float = DEFAULT_MISMATCH_COMPONENT_WEIGHT,
    count_trailing_as_mismatches: bool = True,
    rank_results: bool = False,
) -> list[dict[str, Any]]:
    """Score a batch of off-target alignment results using GeneWeaver's formats.

    Supports both:
    1. Flat match lists (e.g., ``list[AlignmentMatch]`` returned by
       ``cpu_alignment.find_off_targets`` or ``cuda_alignment.find_off_targets_gpu``,
       or flat match dicts returned by ``alignment_report.flatten_alignment_results``).
    2. Nested FASTA-record alignment results (``[{"record_id": ..., "matches": [...]}]``
       returned by ``cpu_alignment.find_off_targets_in_records``).

    Args:
        target_sequence: Reference CRISPR guide / target DNA sequence.
        alignment_results: List of ``AlignmentMatch`` objects, flat match dicts,
            or record dicts with ``record_id`` and ``matches``.
        genomic_sequences: Optional mapping of ``record_id -> genome DNA string``
            used for PAM identification when scoring nested record results.
        pam_sequence: Configurable PAM motif pattern (default: ``"NGG"``).
        pam_pattern_weights: Optional mapping of PAM pattern to efficiency weight.
        pam_orientation: ``"3_prime"`` (default) or ``"5_prime"``.
        seed_region_length: PAM-proximal seed length assumption (default: ``12``).
        max_pam_search_distance: Search radius around expected PAM position.
        pam_decay_rate: Distance decay rate for PAM proximity scoring.
        seed_weight: Mismatch penalty weight inside the seed region.
        distal_weight: Mismatch penalty weight outside the seed region.
        position_weights: Optional per-position mismatch penalty weights.
        use_distance_weighting: Whether to scale mismatch weights by PAM distance.
        pam_component_weight: Weight of PAM component in severity score.
        mismatch_component_weight: Weight of weighted mismatch score in severity score.
        count_trailing_as_mismatches: Passed to :func:`count_mismatches`.
        rank_results: If True, sort each record's matches (or flat results) by
            calculated severity score via :func:`rank_off_targets`.

    Returns:
        For flat inputs, a list of scored match dictionaries.
        For nested record inputs, a list of ``{"record_id": ..., "scored_matches": [...]}``
        dictionaries preserving the input record and match order (or ranked within
        each record when ``rank_results=True``).

    Raises:
        ValueError: If inputs are not a list, contain malformed records/matches,
            or ``target_sequence`` is invalid.
    """
    cleaned_target = validate_scoring_dna(target_sequence, field_name="target_sequence")

    if not isinstance(alignment_results, list):
        raise ValueError(
            f"alignment_results must be a list, got {type(alignment_results).__name__}."
        )

    if genomic_sequences is not None and not isinstance(genomic_sequences, dict):
        raise ValueError(
            f"genomic_sequences must be a dict mapping record_id to sequence, "
            f"got {type(genomic_sequences).__name__}."
        )

    if not alignment_results:
        return []

    is_nested_records = isinstance(alignment_results[0], dict) and "matches" in alignment_results[0]

    if is_nested_records:
        scored_records: list[dict[str, Any]] = []
        for record in alignment_results:
            if not isinstance(record, dict):
                raise ValueError(
                    f"Invalid record format: expected dict, got {type(record).__name__}."
                )
            if "record_id" not in record or record["record_id"] is None:
                raise ValueError("Record is missing required 'record_id' field.")
            if "matches" not in record or record["matches"] is None:
                raise ValueError(
                    f"Record '{record.get('record_id')}' is missing required 'matches' field."
                )
            if not isinstance(record["matches"], (list, tuple)):
                raise ValueError(
                    f"Record '{record.get('record_id')}' matches must be a list or tuple, "
                    f"got {type(record['matches']).__name__}."
                )

            record_id = record["record_id"]
            genome_ctx = genomic_sequences.get(record_id) if genomic_sequences else None

            scored_matches = [
                {
                    "record_id": record_id,
                    **score_off_target(
                        cleaned_target,
                        match,
                        genomic_sequence=genome_ctx,
                        pam_sequence=pam_sequence,
                        pam_pattern_weights=pam_pattern_weights,
                        pam_orientation=pam_orientation,
                        seed_region_length=seed_region_length,
                        max_pam_search_distance=max_pam_search_distance,
                        pam_decay_rate=pam_decay_rate,
                        seed_weight=seed_weight,
                        distal_weight=distal_weight,
                        position_weights=position_weights,
                        use_distance_weighting=use_distance_weighting,
                        pam_component_weight=pam_component_weight,
                        mismatch_component_weight=mismatch_component_weight,
                        count_trailing_as_mismatches=count_trailing_as_mismatches,
                    ),
                }
                for match in record["matches"]
            ]
            if rank_results:
                scored_matches = rank_off_targets(
                    scored_matches,
                    pam_weight=pam_component_weight,
                    mismatch_weight=mismatch_component_weight,
                )
            scored_records.append(
                {
                    "record_id": record_id,
                    "scored_matches": scored_matches,
                }
            )
        return scored_records

    # Flat list of AlignmentMatch, flat match dicts, or DNA strings
    scored_flat: list[dict[str, Any]] = []
    for item in alignment_results:
        record_id = item.get("record_id") if isinstance(item, dict) else None
        genome_ctx = (
            genomic_sequences.get(record_id)
            if (genomic_sequences is not None and record_id is not None)
            else None
        )
        scored = score_off_target(
            cleaned_target,
            item,
            genomic_sequence=genome_ctx,
            pam_sequence=pam_sequence,
            pam_pattern_weights=pam_pattern_weights,
            pam_orientation=pam_orientation,
            seed_region_length=seed_region_length,
            max_pam_search_distance=max_pam_search_distance,
            pam_decay_rate=pam_decay_rate,
            seed_weight=seed_weight,
            distal_weight=distal_weight,
            position_weights=position_weights,
            use_distance_weighting=use_distance_weighting,
            pam_component_weight=pam_component_weight,
            mismatch_component_weight=mismatch_component_weight,
            count_trailing_as_mismatches=count_trailing_as_mismatches,
        )
        if record_id is not None:
            scored["record_id"] = record_id
        scored_flat.append(scored)

    if rank_results:
        return rank_off_targets(
            scored_flat,
            pam_weight=pam_component_weight,
            mismatch_weight=mismatch_component_weight,
        )

    return scored_flat
