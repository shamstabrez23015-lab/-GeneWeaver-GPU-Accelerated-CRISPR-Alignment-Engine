# Biological Scoring Foundation — Assumptions & Design

> [!IMPORTANT]
> **Scientific Scope Disclaimer**
> Mismatch counting and PAM proximity metrics implemented in
> [`src/biological_scoring.py`](../src/biological_scoring.py) are foundational
> structural features intended for downstream severity ranking. **Mismatch counting
> and PAM proximity alone do not constitute a scientifically or experimentally
> validated biological risk score** (for example, they do not model Cas9 binding
> thermodynamics, bulges, mismatch base identity weights, or chromatin accessibility).

---

## 1. DNA Sequence Representation

- Reuses GeneWeaver's project-wide alphabet from `src/config.py`:
  `VALID_DNA_BASES = {"A", "T", "G", "C", "N"}`.
- All DNA inputs are cleaned by stripping whitespace (`" "`, `"\t"`, `"\n"`, `"\r"`)
  and normalizing to uppercase.
- In nucleotide mismatch counting (`count_mismatches`), `'N'` is treated strictly as
  an unmatched base against `'A'`, `'T'`, `'G'`, or `'C'` (consistent with
  `src/cpu_alignment.py` and `src/cuda_alignment.py`).

---

## 2. PAM Sequence Identification Assumptions (`Task 2`)

### Default Nuclease Profile (SpCas9)

- **Default PAM motif (`pam_sequence`)**: `"NGG"` (canonical *Streptococcus pyogenes* Cas9).
- **Default orientation (`pam_orientation`)**: `"3_prime"` (immediately downstream of
  the protospacer target on the genomic strand).
  - `"5_prime"` orientation is also supported (e.g., Cas12a / Cpf1 variants where the
    PAM sits immediately upstream of the target).
- **Wildcard semantics in PAM motifs**:
  - Inside `pam_sequence`, `'N'` matches any valid base in `{A, T, G, C, N}`.
  - Concrete bases (`A`, `T`, `G`, `C`) in `pam_sequence` require an exact match in
    the observed genomic sequence; an ambiguous `'N'` in genomic reads does not
    satisfy a concrete PAM base requirement.

### Genomic PAM Proximity

- When a genomic sequence and match coordinates `(start, end)` (or explicit
  `pam_position`) are supplied:
  - Canonical 3' PAM position is `alignment_end`.
  - Canonical 5' PAM position is `alignment_start - len(pam_sequence)`.
  - If the motif matches at `distance_bp` bases from the canonical boundary
    (within `max_pam_search_distance`), motif proximity is computed as:
    $$\text{motif\_proximity\_score} = \frac{1}{1 + \text{distance\_bp}}$$
    yielding `1.0` for immediately adjacent canonical PAMs (`distance_bp == 0`).

### Mismatch-to-PAM Positional Proximity

- **Default seed region length (`seed_region_length`)**: `12` nucleotides adjacent
  to the PAM boundary (configurable positive integer).
- **Distance definition (1-based nucleotides from the PAM boundary)**:
  - For `"3_prime"` PAMs: `distance_nt = guide_length - mismatch_pos`
    (index `guide_length - 1` is `1` nt from the PAM; index `0` is `guide_length` nt away).
  - For `"5_prime"` PAMs: `distance_nt = mismatch_pos + 1`
    (index `0` is `1` nt from the PAM).
- Mismatches with `distance_nt <= seed_region_length` are counted as
  `seed_mismatch_count`; others are counted as `distal_mismatch_count`.

### Safe Handling of Missing or Invalid PAM Information

- Missing (`None`, `""`), truncated (near contig boundaries), out-of-bounds
  (`pam_position < 0`), or invalid-character PAM inputs do **not** crash scoring.
- They return structured results with `pam_valid = False`, `pam_present = False`,
  `pam_proximity_score = 0.0`, and an explicit diagnostic `pam_status`.

---

## 3. Mismatch Counting Assumptions (`Task 3`)

- Compares `target_sequence` and `off_target_sequence` over `min_len = min(len(target), len(off_target))`.
- Never raises `IndexError` when sequence lengths differ.
- By default (`count_trailing_as_mismatches=True`), unmatched positions in `[min_len, max_len)`
  are included in `mismatch_positions` and `mismatch_count` so truncated or extended
  sequences cannot appear identical.
- Exposes `mismatch_ratio`, `identity_fraction`, `lengths_equal`, `length_difference`,
  and `overlap_mismatch_count` for future severity ranking in later Week 3 days.
