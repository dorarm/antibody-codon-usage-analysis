"""This module contains the biological data tables and relevant conversion functions."""

from itertools import product

import numpy as np
from Bio.Seq import Seq

# Biological data tables

# These tables are adapted from MATLAB's nt2int, aa2int, baselookup,
# and aminolookup functions.
# N represents an unknown nucleotide, and X represents an unknown amino acid.
# Other ambiguity symbols are not supported.
NT_2_INT = {
    "A": 1,
    "C": 2,
    "G": 3,
    "T": 4,
    "N": 0,  # Unknown nucleotide
}
NT_2_INT = {key: np.uint8(value) for key, value in NT_2_INT.items()}

INT_2_NT = {value: key for key, value in NT_2_INT.items()}

AA_2_INT = {
    "A": 1,
    "R": 2,
    "N": 3,
    "D": 4,
    "C": 5,
    "Q": 6,
    "E": 7,
    "G": 8,
    "H": 9,
    "I": 10,
    "L": 11,
    "K": 12,
    "M": 13,
    "F": 14,
    "P": 15,
    "S": 16,
    "T": 17,
    "W": 18,
    "Y": 19,
    "V": 20,
    "*": 21,  # Translation stop
    "X": 0,  # Unknown amino acid
}
AA_2_INT = {key: np.uint8(value) for key, value in AA_2_INT.items()}

INT_2_AA = {value: key for key, value in AA_2_INT.items()}

AA_2_NAME = {
    "A": "Ala",
    "R": "Arg",
    "N": "Asn",
    "D": "Asp",
    "C": "Cys",
    "Q": "Gln",
    "E": "Glu",
    "G": "Gly",
    "H": "His",
    "I": "Ile",
    "L": "Leu",
    "K": "Lys",
    "M": "Met",
    "F": "Phe",
    "P": "Pro",
    "S": "Ser",
    "T": "Thr",
    "W": "Trp",
    "Y": "Tyr",
    "V": "Val",
    "*": "END",  # Translation stop
    "X": "Xaa",  # Unknown amino acid
}
NAME_2_AA = {value: key for key, value in AA_2_NAME.items()}

AA_2_FULL_NAME = {
    "A": "Alanine",
    "R": "Arginine",
    "N": "Asparagine",
    "D": "Aspartic acid (Aspartate)",
    "C": "Cysteine",
    "Q": "Glutamine",
    "E": "Glutamic acid (Glutamate)",
    "G": "Glycine",
    "H": "Histidine",
    "I": "Isoleucine",
    "L": "Leucine",
    "K": "Lysine",
    "M": "Methionine",
    "F": "Phenylalanine",
    "P": "Proline",
    "S": "Serine",
    "T": "Threonine",
    "W": "Tryptophan",
    "Y": "Tyrosine",
    "V": "Valine",
    "*": "Termination codon (translation stop)",  # Translation stop
    "X": "Any amino acid",  # Unknown amino acid
}
FULL_NAME_2_AA = {value: key for key, value in AA_2_FULL_NAME.items()}

# fmt: off
CODON_2_AA = {
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R", "AGA": "R", "AGG": "R",
    "AAT": "N", "AAC": "N",
    "GAT": "D", "GAC": "D",
    "TGT": "C", "TGC": "C",
    "CAA": "Q", "CAG": "Q",
    "GAA": "E", "GAG": "E",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
    "CAT": "H", "CAC": "H",
    "ATT": "I", "ATC": "I", "ATA": "I",
    "TTA": "L", "TTG": "L", "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "AAA": "K", "AAG": "K",
    "ATG": "M",
    "TTT": "F", "TTC": "F",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S", "AGT": "S", "AGC": "S",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "TGG": "W",
    "TAT": "Y", "TAC": "Y",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TAA": "*", "TAG": "*", "TGA": "*",  # Termination codon (translation stop)
}
# fmt: on

nucleotides = "ACGTN"
all_codons = ["".join(i) for i in product(nucleotides, repeat=3)]

# Codons containing N are translated to X unless their translation is unambiguous
CODON_WITH_N_2_AA = {codon: "X" for codon in all_codons}
CODON_WITH_N_2_AA.update(CODON_2_AA)

# Add mappings for codons with "N" that can be unambiguously determined
# Relevant to the following 8 codons:
# ACN: T
# CCN: P
# CGN: R
# CTN: L
# GCN: A
# GGN: G
# GTN: V
# TCN: S
for codon in all_codons:
    if codon.count("N") == 1:
        possible_codons = [
            codon.replace("N", nucleotide)
            for nucleotide in nucleotides
            if nucleotide != "N"
        ]
        possible_aa = [CODON_2_AA[possible_codon] for possible_codon in possible_codons]
        possible_aa_len = len(set(possible_aa))
        if possible_aa_len == 1:
            CODON_WITH_N_2_AA[codon] = possible_aa[0]

# fmt: off
CODON_2_INT = {
    "GCT": 1, "GCC": 2, "GCA": 3, "GCG": 4,
    "CGT": 5, "CGC": 6, "CGA": 7, "CGG": 8, "AGA": 9, "AGG": 10,
    "AAT": 11, "AAC": 12,
    "GAT": 13, "GAC": 14,
    "TGT": 15, "TGC": 16,
    "CAA": 17, "CAG": 18,
    "GAA": 19, "GAG": 20,
    "GGT": 21, "GGC": 22, "GGA": 23, "GGG": 24,
    "CAT": 25, "CAC": 26,
    "ATT": 27, "ATC": 28, "ATA": 29,
    "TTA": 30, "TTG": 31, "CTT": 32, "CTC": 33, "CTA": 34, "CTG": 35,
    "AAA": 36, "AAG": 37,
    "ATG": 38,
    "TTT": 39, "TTC": 40,
    "CCT": 41, "CCC": 42, "CCA": 43, "CCG": 44,
    "TCT": 45, "TCC": 46, "TCA": 47, "TCG": 48, "AGT": 49, "AGC": 50,
    "ACT": 51, "ACC": 52, "ACA": 53, "ACG": 54,
    "TGG": 55,
    "TAT": 56, "TAC": 57,
    "GTT": 58, "GTC": 59, "GTA": 60, "GTG": 61,
    "TAA": 62, "TAG": 63, "TGA": 64,  # Termination codon (translation stop)
}
# fmt: on
CODON_2_INT = {key: np.uint8(value) for key, value in CODON_2_INT.items()}

INT_2_CODON = {value: key for key, value in CODON_2_INT.items()}

# Codons containing N are encoded as 0
CODON_WITH_N_2_INT = {codon: np.uint8(0) for codon in all_codons}
CODON_WITH_N_2_INT.update(CODON_2_INT)

CODON_INT_2_AA = {key: CODON_2_AA[value] for key, value in INT_2_CODON.items()}


# Conversion functions


def nt_seq2codon_seq_list(nt_seq: str) -> list[str]:
    """Split DNA sequence into codons."""
    codon_seq_list = [nt_seq[i : i + 3] for i in range(0, len(nt_seq), 3)]
    return codon_seq_list


def nt_seq2aa_seq(nt_seq: str) -> str:
    """Translate a DNA sequence into an amino acid sequence."""
    nt_seq = Seq(nt_seq)
    return str(nt_seq.translate())


def codon2int(seq: str) -> list[np.uint8]:
    """Encode a DNA sequence as a sequence of codon integers."""
    codons = nt_seq2codon_seq_list(seq)
    return [CODON_WITH_N_2_INT[codon] for codon in codons]
