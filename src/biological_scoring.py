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

from typing import Any, Iterable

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
    pam_orientation: str = DEFAULT_PAM_ORIENTATION,
    pam_position: int | None = None,
    seed_region_length: int = DEFAULT_SEED_LENGTH,
    max_pam_search_distance: int = 0,
    count_trailing_as_mismatches: bool = True,
) -> dict[str, Any]:
    """Evaluate foundational biological scoring features for one off-target match.

    Combines nucleotide mismatch analysis (Task 3) and PAM sequence proximity
    analysis (Task 2) for a single off-target alignment result. Designed to run
    independently from any UI/dashboard and serve as structured input for
    future severity-ranking algorithms.

    Args:
        target_sequence: Reference CRISPR guide / target DNA sequence.
        alignment_result: An ``AlignmentMatch``, flat match ``dict``, or
            off-target DNA string.
        genomic_sequence: Optional full genomic DNA string for PAM lookup.
        observed_pam: Optional explicit observed PAM sequence string.
        pam_sequence: Configurable PAM motif pattern (default: ``"NGG"``).
        pam_orientation: ``"3_prime"`` (default) or ``"5_prime"``.
        pam_position: Optional explicit 0-based PAM start position.
        seed_region_length: PAM-proximal seed length assumption (default: ``12``).
        max_pam_search_distance: Optional search window around expected PAM.
        count_trailing_as_mismatches: Whether length differences count as
            mismatches when target and off-target lengths differ.

    Returns:
        Dictionary of structural mismatch and PAM proximity features.

    Raises:
        ValueError: If ``target_sequence`` or ``alignment_result`` is invalid.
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

    return {
        "target_sequence": cleaned_target,
        "off_target_sequence": off_target_seq,
        "start": match_data["start"],
        "end": match_data["end"],
        "mismatch_count": mismatch_analysis["mismatch_count"],
        "mismatch_positions": mismatch_analysis["mismatch_positions"],
        "lengths_equal": mismatch_analysis["lengths_equal"],
        "pam_present": pam_analysis["pam_present"],
        "pam_valid": pam_analysis["pam_valid"],
        "pam_proximity_score": pam_analysis["pam_proximity_score"],
        "seed_mismatch_count": pam_analysis["seed_mismatch_count"],
        "distal_mismatch_count": pam_analysis["distal_mismatch_count"],
        "mismatch_analysis": mismatch_analysis,
        "pam_analysis": pam_analysis,
        "is_validated_risk_score": False,
        "scoring_note": _DISCLAIMER_NOTE,
    }


def score_alignment_results(
    target_sequence: str,
    alignment_results: list[Any],
    *,
    genomic_sequences: dict[str, str] | None = None,
    pam_sequence: Any = DEFAULT_PAM_SEQUENCE,
    pam_orientation: str = DEFAULT_PAM_ORIENTATION,
    seed_region_length: int = DEFAULT_SEED_LENGTH,
    max_pam_search_distance: int = 0,
    count_trailing_as_mismatches: bool = True,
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
        pam_orientation: ``"3_prime"`` (default) or ``"5_prime"``.
        seed_region_length: PAM-proximal seed length assumption (default: ``12``).
        max_pam_search_distance: Search radius around expected PAM position.
        count_trailing_as_mismatches: Passed to :func:`count_mismatches`.

    Returns:
        For flat inputs, a list of scored match dictionaries.
        For nested record inputs, a list of ``{"record_id": ..., "scored_matches": [...]}``
        dictionaries preserving the input record and match order.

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
                        pam_orientation=pam_orientation,
                        seed_region_length=seed_region_length,
                        max_pam_search_distance=max_pam_search_distance,
                        count_trailing_as_mismatches=count_trailing_as_mismatches,
                    ),
                }
                for match in record["matches"]
            ]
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
            pam_orientation=pam_orientation,
            seed_region_length=seed_region_length,
            max_pam_search_distance=max_pam_search_distance,
            count_trailing_as_mismatches=count_trailing_as_mismatches,
        )
        if record_id is not None:
            scored["record_id"] = record_id
        scored_flat.append(scored)

    return scored_flat
