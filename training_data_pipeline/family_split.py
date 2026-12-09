#!/usr/bin/env python3
# requires: python>=3.10
"""
family_split.py — Shared connected-family Union-Find splitter & ID loaders (Phase 1).

Used by generate_training_data.py and stage1_build_cesar_inputs.py so train/test
splits are strictly gene-family-disjoint with zero transcript or paralog-pair leakage.
"""

import csv
import logging
import random
from collections import defaultdict
from typing import Dict, List, Set, Tuple

logger = logging.getLogger(__name__)


class UnionFind:
    """Disjoint-set structure for connected paralog-family components."""

    def __init__(self) -> None:
        self.parent: Dict[str, str] = {}
        self.rank: Dict[str, int] = {}

    def add(self, x: str) -> None:
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.add(x)
            return x
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def load_ensg_enst_map(ensg_enst_file: str) -> Dict[str, str]:
    """Read ensg_to_enst.tsv -> {ENSG_id: ENST_id}."""
    mapping: Dict[str, str] = {}
    with open(ensg_enst_file, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("ensg") or line.startswith("#"):
                continue
            parts = line.strip().split("\t")
            if len(parts) >= 2 and parts[0] and parts[1]:
                mapping[parts[0]] = parts[1]
    logger.info("Loaded %d ENSG->ENST mappings", len(mapping))
    return mapping


def load_positives(orthologs_csv: str, ensg_enst_map: Dict[str, str]) -> List[str]:
    """Read one_to_one_orthologs.csv -> deduplicated deterministic list of ENST IDs."""
    seen: Set[str] = set()
    positives: List[str] = []
    skipped = 0
    with open(orthologs_csv, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            ensg = row.get("human_gene_id", "").strip()
            if not ensg:
                continue
            enst = ensg_enst_map.get(ensg)
            if enst:
                if enst not in seen:
                    seen.add(enst)
                    positives.append(enst)
            else:
                skipped += 1
    logger.info("Resolved %d unique positive transcripts (%d skipped)", len(positives), skipped)
    return positives


def load_neg_pairs(neg_pairs_file: str, ensg_enst_map: Dict[str, str]) -> List[Tuple[str, str]]:
    """Parse ortholog_paralog_pair_negatives.txt -> deduplicated [(ENST_para, ENST_orth)]."""
    seen: Set[Tuple[str, str]] = set()
    resolved: List[Tuple[str, str]] = []
    skipped = 0
    with open(neg_pairs_file, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            parts = s.split("-")
            if len(parts) != 2:
                skipped += 1
                continue
            ensg_orth, ensg_para = parts[0].strip(), parts[1].strip()
            enst_orth = ensg_enst_map.get(ensg_orth)
            enst_para = ensg_enst_map.get(ensg_para)
            if enst_orth and enst_para:
                pair = (enst_para, enst_orth)
                if pair not in seen:
                    seen.add(pair)
                    resolved.append(pair)
            else:
                skipped += 1
    logger.info("Resolved %d unique negative pairs (%d skipped)", len(resolved), skipped)
    return resolved


def split_by_connected_family(
    pos_transcripts: List[str],
    neg_pairs: List[Tuple[str, str]],
    test_split: float = 0.2,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[Tuple[str, str]], List[Tuple[str, str]]]:
    """
    Partition pos_transcripts and neg_pairs at the connected paralog-family level
    so zero transcripts or paralog pairs cross between train and test.
    """
    uf = UnionFind()
    for t in pos_transcripts:
        uf.add(t)
    for para, orth in neg_pairs:
        uf.union(para, orth)

    comp_pos: Dict[str, List[str]] = defaultdict(list)
    comp_neg: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    all_comps: Set[str] = set()

    for t in pos_transcripts:
        c = uf.find(t)
        comp_pos[c].append(t)
        all_comps.add(c)
    for pair in neg_pairs:
        c = uf.find(pair[0])
        comp_neg[c].append(pair)
        all_comps.add(c)

    comps_sorted = sorted(all_comps)
    rng = random.Random(seed)
    rng.shuffle(comps_sorted)

    n_test = int(round(len(comps_sorted) * test_split))
    if len(comps_sorted) >= 2 and test_split > 0:
        n_test = max(1, min(n_test, len(comps_sorted) - 1))

    test_comps = set(comps_sorted[:n_test])
    train_comps = set(comps_sorted[n_test:])
    assert train_comps.isdisjoint(test_comps)

    train_pos = [t for c in sorted(train_comps) for t in comp_pos.get(c, [])]
    test_pos = [t for c in sorted(test_comps) for t in comp_pos.get(c, [])]
    train_neg = [p for c in sorted(train_comps) for p in comp_neg.get(c, [])]
    test_neg = [p for c in sorted(test_comps) for p in comp_neg.get(c, [])]

    return train_pos, test_pos, train_neg, test_neg
