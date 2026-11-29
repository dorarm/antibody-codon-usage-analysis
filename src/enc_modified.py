"""Modified Effective Number of Codons (ENC) implementation.

Adapted from the codon-bias Python package (version 0.3.1) by Alon Diament.
https://github.com/alondmnt/codon-bias/tree/v0.3.1

Modification: added support for codon-count dictionaries while retaining
the original sequence-based calculation.
"""

import numpy as np
from codonbias.scores import ScalarScore, WeightScore
from codonbias.stats import BaseCounter, CodonCounter


class EffectiveNumberOfCodonsModified(ScalarScore, WeightScore):
    """
    Effective Number of Codons (ENC, Wright, Gene, 1990).

    This model measures the deviation of synonymous codon usage from
    uniformity based on a statistical model analogous to the effective
    number of alleles in genetics. The score for a sequence is the
    effective number of codons in use, and ranges from 20 (very strong
    bias: a single codon per amino acid) to 61 (uniform use of all
    codons). Thus, this score is expected to be negatively correlated
    with most other codon bias measures.

    The model has also been extended to codon pairs by Alexaki et al.
    (JMB, 2019). The `k_mer` parameter can be used to calculate ENC for
    codon pairs as well as longer k-mers.

    When `bg_correction` is True, a background correction procedure is
    performed as proposed by Novembre (MBE, 2002). This procedure
    estimates the background codon composition of each sequence using
    the independent probabilities of observing each of the 4 bases in
    the 3 codon positions. This implementation learns the nucleotide
    probabilities from the provided coding sequence. However, if the
    parameter `background` is given to get_score(), this background
    sequence will be used instead.

    The parameters `robust`, `pseudocount` and `mean` introduce additional
    improvements to the estimation of the effective number as proposed by
    Sun, Yang & Xia (MBE, 2013). They are activated by default, and
    remove, for example, the strong dependency between ENC and sequence
    length.

    Parameters
    ----------
    k_mer : int, optional
        Extends the model to codon k-mers. For example, codon pairs, as
        suggested by Alexaki et al. (JMB, 2019), by default 1
    bg_correction : bool, optional
        Background correction based on Novembre (MBE, 2002), by default
        False
    robust : bool, optional
        Robust estimation of F values that is less sensitive to small
        counts. Proposed improvement by Sun, Yang & Xia (MBE, 2013), by
        default True
    pseudocount : int, optional
        Pseudocounts added to codon statistics. Proposed improvement by
        Sun, Yang & Xia (MBE, 2013), by default 1
    mean : {'weighted', 'unweighted'}, optional
        Weighted average of F across amino acids by their frequency.
        Proposed improvement by Sun, Yang & Xia (MBE, 2013), by default
        'weighted'
    genetic_code : int, optional
        NCBI genetic code ID, by default 1

    See Also
    --------
    codonbias.scores.RelativeSynonymousCodonUsage

    codonbias.scores.RelativeCodonBiasScore
    """

    def __init__(
        self,
        k_mer=1,
        bg_correction=False,
        robust=True,
        pseudocount=1,
        mean="weighted",
        genetic_code=1,
    ):
        self.k_mer = k_mer
        self.bg_correction = bg_correction
        self.robust = robust
        self.pseudocount = pseudocount
        self.mean = mean
        self.counter = CodonCounter(
            k_mer=k_mer, concat_index=True, genetic_code=genetic_code, ignore_stop=True
        )  # score is not defined for STOP codons

        self.template = self.counter.count("").get_aa_table().to_frame()
        self.aa_deg = self.template.groupby("aa").size()

        self.BCC_unif = self._calc_BCC(self._calc_BNC(""))

    def get_score(self, seq_or_counts, slice=None, **kwargs):
        if isinstance(seq_or_counts, dict):
            return self._calc_score(seq_or_counts, **kwargs)
        return super().get_score(seq_or_counts, slice=slice, **kwargs)

    def _calc_seq_weights(self, seq, background=None):
        return 1 / self._calc_F(seq, background=background)[0]["F"]

    def _calc_score(self, seq_or_counts, background=None):
        if isinstance(seq_or_counts, str):
            F, P, N = self._calc_F(seq_or_counts, background=background)
        elif isinstance(seq_or_counts, dict):
            F, P, N = self._calc_F(seq_or_counts, is_counts=True, background=background)
        else:
            raise TypeError(
                "Input should be a sequence string or a codon counts dictionary."
            )

        F["deg"] = self.aa_deg
        F["N"] = N
        deg_count = F.groupby("deg").size().to_frame("deg_count")

        if self.mean == "unweighted":
            # at least 2 samples from AA to be included
            F = (
                F.loc[(N > 1) & (F["F"] > 1e-6) & np.isfinite(F["F"])]
                .groupby("deg")
                .mean()
                .join(deg_count, how="right")
            )
        elif self.mean == "weighted":
            # weighted mean: Sun, Yang & Xia 2013
            F["F"] = F["F"] * F["N"]
            F = F.groupby("deg")["F"].sum() / F.groupby("deg")["N"].sum()
            F = F.to_frame("F").join(deg_count, how="right")
        else:
            raise ValueError(f'unknown mean="{self.mean}"')

        # missing AA cases
        miss_3 = np.isnan(F.loc[3, "F"])
        F["F"] = F["F"].fillna(1 / F.index.to_series())  # use 1/deg
        if miss_3:
            F.loc[3, "F"] = 0.5 * (F.loc[2, "F"] + F.loc[4, "F"])

        ENC = (F["deg_count"] / F["F"]).sum()
        return min([len(P), ENC]) ** (1 / self.k_mer)

    def _calc_F(self, seq_or_counts, is_counts=False, background=None):
        if is_counts:
            counts = self.counter.count("").get_aa_table()
            STOP_CODONS = ["TAA", "TAG", "TGA"]
            # Update the counts DataFrame with the actual counts from the dictionary
            for codon, count in seq_or_counts.items():
                if codon not in STOP_CODONS:
                    aa = counts.index[counts.index.get_level_values("codon") == codon][
                        0
                    ][0]
                    counts.loc[(aa, codon)] = count
        else:
            counts = self.counter.count(seq_or_counts).get_aa_table()

        counts += self.pseudocount  # Sun, Yang & Xia 2013

        N = counts.groupby("aa").sum()
        P = counts / N

        if background is None:
            background = seq_or_counts
        if self.bg_correction:
            BCC = self._calc_BCC(self._calc_BNC(background))
        else:
            BCC = self.BCC_unif

        if not self.robust:
            chi2 = N * ((P - BCC) ** 2 / BCC).groupby("aa").sum()  # Novembre 2002
            F = ((chi2 + N - self.aa_deg) / (N - 1) / self.aa_deg).to_frame("F")
            # converges to Wright 1990 for BCC_unif
        else:
            chi2 = ((P - BCC) ** 2 / BCC).groupby("aa").sum()  # modified Novembre 2002
            F = ((chi2 + 1) / self.aa_deg).to_frame("F")
            # converges to Sun, Yang & Xia 2013 for BCC_unif, i.e., sum(p**2)

        return F, P, N

    def _calc_BNC(self, seq):
        """Compute the background NUCLEOTIDE composition of the sequence."""
        BNC = BaseCounter(seq).get_table(normed=True)

        return BNC

    def _calc_BCC(self, BNC):
        """Compute the background CODON composition of the sequence."""
        BCC = self.template.copy()
        BCC["bcc"] = [
            np.prod([BNC[c] for c in cod])
            for cod in BCC.index.get_level_values("codon")
        ]
        BCC = BCC["bcc"]
        BCC /= BCC.groupby("aa").sum()

        return BCC
