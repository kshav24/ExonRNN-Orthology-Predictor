#!/usr/bin/env python3
# requires: python>=3.10
"""
utils.py — Fixed CESAR pipeline utilities (Phase 1).

Fixes vs legacy utils.py:
  - Preserves trailing spaces in CESAR stdout (rstrip('\\r\\n') instead of .strip()).
  - Configurable UCSC_TOOLS_DIR and CESAR_TOOLS_DIR via environment variables
    with safe auto-detection fallbacks for both local laptop and ssh tower.
  - Safe subprocess invocation (shell=False for list commands, explicit cwd).
  - Robust multi-line FASTA / CESAR2 / CESAR3 alignment parser.
"""

import logging
import os
import shlex
import subprocess
import tempfile
from typing import Dict, List, Optional, Sequence, Union

logger = logging.getLogger(__name__)

_DEFAULT_TOOL_DIRS = [
    "/home/keshav/ucsc_tools",
    "/home/keshav/CESAR2.0/tools",
    "/home/keshav/CESAR2.0/kent/bin",
    "/home/macatamo/bin",
    "/home/macatamo/keshav/cesar3/tools",
    "/home/macatamo/keshav/ucsc_tools",
]


def _build_tool_env() -> Dict[str, str]:
    env = os.environ.copy()
    extra_dirs: List[str] = []
    for var in ("UCSC_TOOLS_DIR", "CESAR_TOOLS_DIR"):
        val = env.get(var, "").strip()
        if val:
            extra_dirs.extend(p for p in val.split(os.pathsep) if p)
    for d in _DEFAULT_TOOL_DIRS:
        if os.path.isdir(d) and d not in extra_dirs:
            extra_dirs.append(d)
    if extra_dirs:
        env["PATH"] = os.pathsep.join(extra_dirs) + os.pathsep + env.get("PATH", "")
    return env


def run_subprocess(
    command: Union[Sequence[str], str],
    return_output: bool = False,
    cwd: Optional[str] = None,
) -> Optional[str]:
    """
    Execute a subprocess safely without shell injection.
    When return_output=True, preserves trailing spaces (rstrip('\\r\\n') only)
    so CESAR alignments ending in intron spaces are never truncated.
    """
    env = _build_tool_env()
    if isinstance(command, str):
        cmd_list = shlex.split(command)
    else:
        cmd_list = list(command)

    result = subprocess.run(
        cmd_list,
        shell=False,
        capture_output=True,
        env=env,
        cwd=cwd,
    )
    stdout_text = result.stdout.decode("utf-8", errors="replace")
    stderr_text = result.stderr.decode("utf-8", errors="replace")

    if result.returncode != 0:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(cmd_list)}\n{stderr_text}")

    if return_output:
        return stdout_text.rstrip("\r\n")
    return None


def create_temp_file(prefix: str = "cesar_") -> str:
    """Create a temp file in /dev/shm (RAM-backed) if available, else system temp."""
    tmp_dir = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
    fd, path = tempfile.mkstemp(dir=tmp_dir, prefix=prefix)
    os.close(fd)
    return path


create_temp_devshm = create_temp_file


def fasta_to_dict(fasta_file: str) -> Dict[str, str]:
    """Parse FASTA -> {header_first_word: sequence}."""
    if not os.path.isfile(fasta_file):
        raise FileNotFoundError(f"FASTA file not found: {fasta_file}")
    result: Dict[str, str] = {}
    seq_id: Optional[str] = None
    seq_parts: List[str] = []
    with open(fasta_file, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if seq_id is not None:
                    result[seq_id] = "".join(seq_parts)
                seq_id = line[1:].split()[0]
                seq_parts = []
            else:
                seq_parts.append(line)
    if seq_id is not None:
        result[seq_id] = "".join(seq_parts)
    return result


def parse_cesar_alignment(raw_text: str) -> Optional[Dict[str, str]]:
    """
    Parse CESAR2 / CESAR3 stdout FASTA alignment safely.
    - Ignores prepended non-'>' warning lines.
    - Supports multi-line FASTA sequence blocks.
    - Preserves spaces in sequence lines (only strips '\\r\\n').
    Returns {'ref_header', 'ref_seq', 'query_header', 'query_seq'} or None.
    """
    if not raw_text:
        return None
    records: List[tuple[str, str]] = []
    cur_header: Optional[str] = None
    cur_seq: List[str] = []

    for line in raw_text.splitlines():
        clean_line = line.rstrip("\r\n")
        if clean_line.startswith(">"):
            if cur_header is not None:
                records.append((cur_header, "".join(cur_seq)))
            cur_header = clean_line
            cur_seq = []
        elif cur_header is not None:
            # Do NOT strip spaces: CESAR uses spaces ' ' to represent introns in ref_seq
            if clean_line != "":
                cur_seq.append(clean_line)

    if cur_header is not None:
        records.append((cur_header, "".join(cur_seq)))

    if len(records) < 2:
        return None

    return {
        "ref_header": records[0][0],
        "ref_seq": records[0][1],
        "query_header": records[1][0],
        "query_seq": records[1][1],
    }


_COMP_TABLE = str.maketrans("ATGCatgcNn-", "TACGtacgNn-")


def reverse_comp(sequence: str) -> str:
    """Reverse complement DNA sequence (preserves case and gaps)."""
    return sequence.translate(_COMP_TABLE)[::-1]


def get_sequence_from_2bit(start: int, end: int, chrom: str, two_bit_file: str) -> str:
    """Extract 0-based half-open [start, end) sequence from a .2bit file."""
    if start < 0:
        start = 0
    if start >= end:
        raise ValueError(f"Invalid coordinates: {chrom}:{start}-{end}")
    cmd = ["twoBitToFa", f"{two_bit_file}:{chrom}:{start}-{end}", "stdout"]
    raw = run_subprocess(cmd, return_output=True) or ""
    return "".join(line for line in raw.splitlines() if not line.startswith(">"))


def parse_genepred_line(line: str) -> Dict:
    """Parse one GenePred-format line into gene_info dict."""
    fields = line.strip().split("\t")
    if len(fields) < 8:
        raise ValueError(f"Invalid GenePred line: {line.strip()}")
    exon_coords: List[str] = []
    for pair in fields[7].split(","):
        pair = pair.strip()
        if pair and "-" in pair:
            s_str, e_str = pair.split("-", 1)
            exon_coords.append(f"{int(s_str)}-{int(e_str)}")
    return {
        "transcript_id": fields[0],
        "chromosome": fields[1],
        "strand": fields[2],
        "gene_start": int(fields[3]),
        "gene_end": int(fields[4]),
        "cds_start": int(fields[5]),
        "cds_end": int(fields[6]),
        "exons": exon_coords,
    }


def load_genepred_file(genepred_file: str, transcript_ids: Optional[set] = None) -> Dict[str, Dict]:
    """Load GenePred file -> {transcript_id: gene_info dict}."""
    transcripts: Dict[str, Dict] = {}
    with open(genepred_file, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            try:
                info = parse_genepred_line(line)
                tid = info["transcript_id"]
                if transcript_ids is not None and tid not in transcript_ids:
                    continue
                transcripts[tid] = info
            except ValueError:
                continue
    return transcripts
