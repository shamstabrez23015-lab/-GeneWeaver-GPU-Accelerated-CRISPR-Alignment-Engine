"""DNA sequence alignment memory estimation and audit module for GeneWeaver."""

from typing import Any, Dict, Iterable, Optional

try:
    from src.config import DEFAULT_CHUNK_SIZE
    from src.cpu_alignment import validate_dna_sequence
except (ImportError, ModuleNotFoundError):
    from config import DEFAULT_CHUNK_SIZE
    from cpu_alignment import validate_dna_sequence

# Conservative default VRAM ceiling (4 GB) matching NVIDIA GTX 1650 class GPUs
DEFAULT_GTX1650_VRAM_BYTES = 4 * 1024 * 1024 * 1024


def recommend_chunk_size_for_vram(
    guide_length: int,
    requested_chunk_size: int = DEFAULT_CHUNK_SIZE,
    available_vram_bytes: Optional[int] = None,
    bytes_per_base: int = 1,
    safety_fraction: float = 0.5,
) -> dict[str, Any]:
    """Recommend a safe GPU chunk size within available device VRAM.

    Estimates per-window CUDA device buffer footprint (encoded genome, match
    flags, mismatch counts, and mismatch positions array) and caps the chunk
    size so allocations stay within ``safety_fraction`` of available VRAM
    (defaulting to a 4 GB GTX 1650 ceiling when live VRAM info is unavailable).
    """
    if isinstance(guide_length, bool) or not isinstance(guide_length, int) or guide_length < 1:
        raise ValueError(f"guide_length must be an integer >= 1, got {guide_length!r}.")
    if isinstance(requested_chunk_size, bool) or not isinstance(requested_chunk_size, int) or requested_chunk_size < 1:
        raise ValueError(f"requested_chunk_size must be an integer >= 1, got {requested_chunk_size!r}.")
    if isinstance(bytes_per_base, bool) or not isinstance(bytes_per_base, int) or bytes_per_base < 1:
        raise ValueError(f"bytes_per_base must be an integer >= 1, got {bytes_per_base!r}.")
    if not isinstance(safety_fraction, (int, float)) or isinstance(safety_fraction, bool) or not (0.0 < safety_fraction <= 1.0):
        raise ValueError(f"safety_fraction must be in (0, 1], got {safety_fraction!r}.")
    if available_vram_bytes is not None:
        if isinstance(available_vram_bytes, bool) or not isinstance(available_vram_bytes, int) or available_vram_bytes < 0:
            raise ValueError(f"available_vram_bytes must be a non-negative integer or None, got {available_vram_bytes!r}.")

    vram_budget_source = "measured_free_vram" if available_vram_bytes is not None else "gtx1650_4gb_default"
    effective_vram = available_vram_bytes if available_vram_bytes is not None else DEFAULT_GTX1650_VRAM_BYTES
    usable_vram = int(effective_vram * safety_fraction)

    # Approximate per-window GPU allocation:
    # genome (1*bpb) + is_match (1) + mismatch_counts (4) + mismatch_positions (4 * guide_length)
    estimated_bytes_per_window = bytes_per_base + 1 + 4 + (4 * guide_length)
    overlap = guide_length - 1
    guide_bytes = guide_length * bytes_per_base

    remaining_for_windows = max(0, usable_vram - guide_bytes - (overlap * bytes_per_base))
    max_safe_chunk = max(1, remaining_for_windows // estimated_bytes_per_window)

    recommended = min(requested_chunk_size, max_safe_chunk)
    adjusted = recommended < requested_chunk_size

    return {
        "requested_chunk_size": requested_chunk_size,
        "recommended_chunk_size": recommended,
        "adjusted_for_vram": adjusted,
        "vram_budget_bytes": effective_vram,
        "usable_vram_bytes": usable_vram,
        "vram_budget_source": vram_budget_source,
        "estimated_bytes_per_window": estimated_bytes_per_window,
    }


def estimate_records_memory(
    records: Iterable[dict[str, Any]],
    guide_sequence: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    bytes_per_base: int = 1,
    available_vram_bytes: Optional[int] = None,
) -> Dict[str, Any]:
    """Estimate memory requirements across FASTA records without full-genome concatenation.

    Computes total base-pair counts directly across record sequences to avoid
    allocating an extra combined copy of large FASTA inputs in memory.
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(
            f"chunk_size must be an integer greater than or equal to 1, got {chunk_size}."
        )
    if isinstance(bytes_per_base, bool) or not isinstance(bytes_per_base, int) or bytes_per_base < 1:
        raise ValueError(
            f"bytes_per_base must be an integer greater than or equal to 1, got {bytes_per_base}."
        )

    cleaned_guide = validate_dna_sequence(guide_sequence)
    if not cleaned_guide:
        raise ValueError("Guide sequence cannot be empty.")

    genome_len = 0
    max_record_length = 0
    record_count = 0

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict) or not isinstance(rec.get("sequence"), str):
            raise ValueError(f"Record at index {idx} must be a dict with a string 'sequence'.")
        seq = rec["sequence"]
        # Count non-whitespace bases directly when whitespace is present without copying whole genome
        seq_len = len(seq) if (" " not in seq and "\n" not in seq and "\t" not in seq and "\r" not in seq) else len("".join(seq.split()))
        genome_len += seq_len
        if seq_len > max_record_length:
            max_record_length = seq_len
        record_count += 1

    guide_len = len(cleaned_guide)
    genome_input_bytes = genome_len * bytes_per_base
    guide_input_bytes = guide_len * bytes_per_base
    overlap = guide_len - 1

    if genome_len == 0:
        max_chunk_length = 0
    else:
        effective_span = max_record_length if max_record_length > 0 else genome_len
        max_chunk_length = min(effective_span, chunk_size + overlap)

    chunk_buffer_bytes = max_chunk_length * bytes_per_base
    estimated_peak_device_input_bytes = chunk_buffer_bytes + guide_input_bytes

    vram_guidance = recommend_chunk_size_for_vram(
        guide_length=guide_len,
        requested_chunk_size=chunk_size,
        available_vram_bytes=available_vram_bytes,
        bytes_per_base=bytes_per_base,
    )

    note = (
        "These values are theoretical estimates computed without full-genome concatenation, "
        "not actual measured GPU memory usage, runtime context, or kernel execution overhead."
    )

    return {
        "record_count": record_count,
        "genome_length": genome_len,
        "guide_length": guide_len,
        "chunk_size": chunk_size,
        "bytes_per_base": bytes_per_base,
        "genome_input_bytes": genome_input_bytes,
        "guide_input_bytes": guide_input_bytes,
        "chunk_buffer_bytes": chunk_buffer_bytes,
        "estimated_peak_device_input_bytes": estimated_peak_device_input_bytes,
        "recommended_chunk_size": vram_guidance["recommended_chunk_size"],
        "vram_budget_bytes": vram_guidance["vram_budget_bytes"],
        "adjusted_for_vram": vram_guidance["adjusted_for_vram"],
        "unit": "bytes",
        "note": note,
    }


def estimate_alignment_memory(
    genome_sequence: str,
    guide_sequence: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    bytes_per_base: int = 1,
) -> Dict[str, Any]:
    """Calculate approximate memory requirements for genomic DNA sequence alignment.

    Estimates buffer sizes for the genome, guide sequence, chunk buffer, and peak
    device input memory. For chunked execution, accounts for the required overlap
    between consecutive chunks:
        overlap = guide_length - 1

    Args:
        genome_sequence: Target genomic DNA sequence.
        guide_sequence: Query CRISPR guide RNA / DNA sequence.
        chunk_size: Base chunk size for sequence chunking (default: 100,000).
        bytes_per_base: Encoded memory representation per nucleotide in bytes (default: 1).

    Returns:
        A dictionary containing:
            - genome_length (int): Total number of base pairs in cleaned genome.
            - guide_length (int): Total number of base pairs in cleaned guide.
            - chunk_size (int): Configured chunk size in bases.
            - bytes_per_base (int): Multiplier for memory per base.
            - genome_input_bytes (int): Total raw size of genome sequence in bytes.
            - guide_input_bytes (int): Total raw size of guide sequence in bytes.
            - chunk_buffer_bytes (int): Maximum input chunk buffer size in bytes.
            - estimated_peak_device_input_bytes (int): Peak input buffer memory on device.
            - unit (str): Unit of memory measurement ("bytes").
            - note (str): Disclaimer clarifying that values are theoretical estimates.

    Raises:
        ValueError: If guide sequence is empty, DNA characters are invalid,
                    or chunk_size / bytes_per_base is less than 1.
    """
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
        raise ValueError(
            f"chunk_size must be an integer greater than or equal to 1, got {chunk_size}."
        )

    if not isinstance(bytes_per_base, int) or isinstance(bytes_per_base, bool) or bytes_per_base < 1:
        raise ValueError(
            f"bytes_per_base must be an integer greater than or equal to 1, got {bytes_per_base}."
        )

    cleaned_genome = validate_dna_sequence(genome_sequence)
    cleaned_guide = validate_dna_sequence(guide_sequence)

    if not cleaned_guide:
        raise ValueError("Guide sequence cannot be empty.")

    genome_len = len(cleaned_genome)
    guide_len = len(cleaned_guide)

    genome_input_bytes = genome_len * bytes_per_base
    guide_input_bytes = guide_len * bytes_per_base

    # Consecutive chunks must overlap by (guide_length - 1) bases so no off-target
    # alignments spanning chunk boundaries are missed.
    overlap = guide_len - 1

    if genome_len == 0:
        max_chunk_length = 0
    else:
        max_chunk_length = min(genome_len, chunk_size + overlap)

    chunk_buffer_bytes = max_chunk_length * bytes_per_base
    estimated_peak_device_input_bytes = chunk_buffer_bytes + guide_input_bytes

    note = (
        "These values are theoretical estimates, not actual measured GPU memory "
        "usage, runtime context, or kernel execution overhead."
    )

    return {
        "genome_length": genome_len,
        "guide_length": guide_len,
        "chunk_size": chunk_size,
        "bytes_per_base": bytes_per_base,
        "genome_input_bytes": genome_input_bytes,
        "guide_input_bytes": guide_input_bytes,
        "chunk_buffer_bytes": chunk_buffer_bytes,
        "estimated_peak_device_input_bytes": estimated_peak_device_input_bytes,
        "unit": "bytes",
        "note": note,
    }
