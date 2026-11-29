# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.1
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Paper Figures

# %%
# %load_ext autoreload
# %autoreload 2

# %% tags=["parameters"]
# Parameters are injected by Ploomber.

# %%
import re
from pathlib import Path

import grid
from src.figure_composition import plot_figure

# %%
PAPER_FIGURES_DIR = Path(product["figures"])
PAPER_FIGURES_DIR.mkdir(exist_ok=True, parents=True)

# %% [markdown]
# ## Figure 2
# (from 4.0-plot-antibody-vs-genome-codon-frequencies)

# %%
plot_figure(
    task="4.0",
    paper_figures_dir=PAPER_FIGURES_DIR,
    data_type=data_type,
    chain=chain,
    species=species,
    figure_name="Figure_2",
    vs="genome",
    layout=[[1], [2], [3], [4, 5]],
    legend=True,
    legend_x=290,
    legend_y=-8,
)

# %% [markdown]
# ## Figure 3 and Supplementary Figures 1-8
# (from 4.3-plot-{{species}}-protein-family-[[term_id]]-vs-genome-codon-frequencies; Figure 3 also includes: 4.4-plot-aggregate-jsd-values, 6.0-plot-antibody-measure-vs-randomized-antibody-measure-measure=enc-seed=1000, and 6.0-plot-antibody-measure-vs-randomized-antibody-measure-measure=dcbs-seed=1000)


# %% [markdown]
# ### Protein families analyzed in this study
#
# | Database | Identifier | Description |
# |---|---|---|
# | GO | GO:0003823 | antigen binding |
# | GO | GO:0030234 | enzyme regulator activity |
# | GO | GO:0005215 | transporter activity |
# | PANTHER | PTHR16675 | MHC CLASS I-RELATED |
# | PANTHER | PTHR24356 | SERINE/THREONINE-PROTEIN KINASE |
# | PANTHER | PTHR18945 | NEUROTRANSMITTER GATED ION CHANNEL |
# | InterPro | IPR007110 | Immunoglobulin-like domain |
# | InterPro | IPR001650 | Helicase, C-terminal |
# | InterPro | IPR000719 | Protein kinase domain |
#
# Sources:
# - Gene Ontology (GO): [https://www.ebi.ac.uk/QuickGO](https://www.ebi.ac.uk/QuickGO)
#   and [https://geneontology.org](https://geneontology.org)
# - PANTHER: [https://www.pantherdb.org](https://www.pantherdb.org)
# - InterPro: [https://www.ebi.ac.uk/interpro](https://www.ebi.ac.uk/interpro)


# %%
def plot_figure3_and_s1_to_s8_all_terms(terms):
    figure_names = {
        "GO:0030234": "Figure_3",
        "PTHR24356": "Supplementary_Figure_1",
        "IPR000719": "Supplementary_Figure_2",
        "GO:0003823": "Supplementary_Figure_3",
        "GO:0005215": "Supplementary_Figure_4",
        "PTHR16675": "Supplementary_Figure_5",
        "PTHR18945": "Supplementary_Figure_6",
        "IPR007110": "Supplementary_Figure_7",
        "IPR001650": "Supplementary_Figure_8",
    }

    for term in terms:
        print(f"Term: {term}")
        if term == "GO:0030234":
            layout = [[1], [2], [3], [4, 5], [6, 7, 8]]
        else:
            layout = [[1], [2], [3], [4, 5]]
        plot_figure(
            task="4.3",
            paper_figures_dir=PAPER_FIGURES_DIR,
            data_type=data_type,
            chain=chain,
            species=species,
            term_id=term,
            figure_name=f"{figure_names[term]}_term={term.replace(':', '_')}",
            vs="genome",
            layout=layout,
            legend=True,
            legend_x=250,
            legend_y=-8,
        )


# %%
terms = grid.get_protein_family_grid()
plot_figure3_and_s1_to_s8_all_terms(terms)


# %% [markdown]
# ## Figure 4 (intermediate composition) and Supplementary Figures 17-21
# (from 4.0-plot-antibody-vs-germline-codon-frequencies-sample_length=100000-process_only_silent_mutations=True-sequence_part=alignment_mismatches-germline_part=alignment_mismatches-seed=0; Figure 4 was created by manually adapting Supplementary Figures 18-21)


# %%
def plot_figure4_and_s17_to_s21_all_seeds_and_samplings_and_parts(
    seeds, sample_lengths, sequence_parts, germline_parts
):
    for seed in seeds:
        for sample_length in sample_lengths:
            for sequence_part in sequence_parts:
                for germline_part in germline_parts:
                    if "sequence" in germline_part:
                        vs = "antibodies"
                    else:
                        vs = "germline"
                    print(
                        f"Random seed: {seed}, Sample length: {sample_length}, Sequence part: {sequence_part}, Germline part: {germline_part}"
                    )
                    figure_suffix = (
                        f"sample_length={sample_length}-"
                        f"sequence_part={sequence_part}-"
                        f"germline_part={germline_part}-"
                        f"seed={seed}"
                    )
                    plot_figure(
                        task="4.0_1",
                        paper_figures_dir=PAPER_FIGURES_DIR,
                        data_type=data_type,
                        chain=chain,
                        species=species,
                        seed=seed,
                        sample_length=sample_length,
                        sequence_part=sequence_part,
                        germline_part=germline_part,
                        figure_name=f"Supplementary_Figure_17_{figure_suffix}",
                        vs=vs,
                        layout=[[1, 2]],
                    )
                    plot_figure(
                        task="4.0_2_model1",
                        paper_figures_dir=PAPER_FIGURES_DIR,
                        data_type=data_type,
                        chain=chain,
                        species=species,
                        seed=seed,
                        sample_length=sample_length,
                        sequence_part=sequence_part,
                        germline_part=germline_part,
                        figure_name=f"Supplementary_Figure_18_{figure_suffix}",
                        vs=vs,
                        layout=[[1], [2]],
                    )
                    plot_figure(
                        task="4.0_3_model1",
                        paper_figures_dir=PAPER_FIGURES_DIR,
                        data_type=data_type,
                        chain=chain,
                        species=species,
                        seed=seed,
                        sample_length=sample_length,
                        sequence_part=sequence_part,
                        germline_part=germline_part,
                        figure_name=f"Supplementary_Figure_19_{figure_suffix}",
                        vs=vs,
                        layout=[[1], [2]],
                    )
                    plot_figure(
                        task="4.0_4",
                        paper_figures_dir=PAPER_FIGURES_DIR,
                        data_type=data_type,
                        chain=chain,
                        species=species,
                        seed=seed,
                        sample_length=sample_length,
                        sequence_part=sequence_part,
                        germline_part=germline_part,
                        figure_name=f"Intermediate_Figure_4_{figure_suffix}",  # Adaptations of S18 and S19 used to assemble the final Figure 4 manually
                        vs=vs,
                        layout=[[1], [2], [3]],
                        label=False,
                    )

                    plot_figure(
                        task="4.0_2_model2",
                        paper_figures_dir=PAPER_FIGURES_DIR,
                        data_type=data_type,
                        chain=chain,
                        species=species,
                        seed=seed,
                        sample_length=sample_length,
                        sequence_part=sequence_part,
                        germline_part=germline_part,
                        figure_name=f"Supplementary_Figure_20_{figure_suffix}",
                        vs=vs,
                        layout=[[1]],
                        label=False,
                    )
                    plot_figure(
                        task="4.0_3_model2",
                        paper_figures_dir=PAPER_FIGURES_DIR,
                        data_type=data_type,
                        chain=chain,
                        species=species,
                        seed=seed,
                        sample_length=sample_length,
                        sequence_part=sequence_part,
                        germline_part=germline_part,
                        figure_name=f"Supplementary_Figure_21_{figure_suffix}",
                        vs=vs,
                        layout=[[1], [2]],
                    )


# %%
seeds = [0]
sample_lengths = [100_000]
sequence_parts = ["alignment_mismatches"]
germline_parts = ["alignment_mismatches"]
plot_figure4_and_s17_to_s21_all_seeds_and_samplings_and_parts(
    seeds, sample_lengths, sequence_parts, germline_parts
)


# %% [markdown]
# ## Figures 5 and 6
# (from 4.1-plot-antibody-codon-frequencies-by-criteria, 5.0-plot-antibody-data-unit-clustering-by-criteria)

# %% [markdown]
# ### Figure 5: criteria="disease"


# %%
criteria = "disease"

plot_figure(
    task="4.1",
    paper_figures_dir=PAPER_FIGURES_DIR,
    criteria=criteria,
    data_type=data_type,
    chain=chain,
    species=species,
    figure_name="Figure_5",
    layout=[[1, 2], [3]],
)

# %% [markdown]
# ### Figure 6: criteria="vaccine"


# %%
criteria = "vaccine"

plot_figure(
    task="4.1",
    paper_figures_dir=PAPER_FIGURES_DIR,
    criteria=criteria,
    data_type=data_type,
    chain=chain,
    species=species,
    figure_name="Figure_6",
    layout=[[1, 2], [3]],
)


# %% [markdown]
# ## Figure 7 and Supplementary Figures 15-16
# (from 8.0-plot-antibody-codon-frequencies-along-positions-by-anarci-productive_complete_vdj=True-seed=1)


# %%
def plot_figure7_and_s15_to_s16_all_seeds(seeds):
    for seed in seeds:
        print(f"Random seed: {seed}")
        plot_figure(
            task="8.0",
            paper_figures_dir=PAPER_FIGURES_DIR,
            data_type=data_type,
            chain=chain,
            species=species,
            seed=seed,
            figure_name=f"Figure_7_seed={seed}",
            layout=[[1, 2], [3]],
        )
        plot_figure(
            task="8.0_1",
            paper_figures_dir=PAPER_FIGURES_DIR,
            data_type=data_type,
            chain=chain,
            species=species,
            seed=seed,
            figure_name=f"Supplementary_Figure_15_seed={seed}",
            layout_mode="columns",
            layout=[[1]],
            label=False,
        )
        plot_figure(
            task="8.0_2",
            paper_figures_dir=PAPER_FIGURES_DIR,
            data_type=data_type,
            chain=chain,
            species=species,
            seed=seed,
            figure_name=f"Supplementary_Figure_16_seed={seed}",
            layout_mode="columns",
            layout=[[1]],
            label=False,
        )


# %%
seeds = [1]
plot_figure7_and_s15_to_s16_all_seeds(seeds)

# %% [markdown]
# ## Supplementary Figures 9-11 and Supplementary Figures 12-14
# (from 5.0-plot-antibody-data-unit-clustering-by-criteria)

# %% [markdown]
# ### Supplementary Figures 9-11: criteria="disease"


# %%
criteria = "disease"

plot_figure(
    task="5.0",
    paper_figures_dir=PAPER_FIGURES_DIR,
    criteria=criteria,
    data_type=data_type,
    chain=chain,
    species=species,
    figure_name=f"Supplementary_Figure_9_criteria={criteria}",
    layout=[[1]],
    label=False,
)
plot_figure(
    task="5.0_1",
    paper_figures_dir=PAPER_FIGURES_DIR,
    criteria=criteria,
    data_type=data_type,
    chain=chain,
    species=species,
    figure_name=f"Supplementary_Figure_10_criteria={criteria}",
    layout=[[1, 2], [3]],
)
plot_figure(
    task="5.0_2",
    paper_figures_dir=PAPER_FIGURES_DIR,
    criteria=criteria,
    data_type=data_type,
    chain=chain,
    species=species,
    figure_name=f"Supplementary_Figure_11_criteria={criteria}",
    layout=[[1]],
    label=False,
)


# %% [markdown]
# ### Supplementary Figures 12-14: criteria="vaccine"


# %%
criteria = "vaccine"

plot_figure(
    task="5.0",
    paper_figures_dir=PAPER_FIGURES_DIR,
    criteria=criteria,
    data_type=data_type,
    chain=chain,
    species=species,
    figure_name=f"Supplementary_Figure_12_criteria={criteria}",
    layout=[[1]],
    label=False,
)
plot_figure(
    task="5.0_1",
    paper_figures_dir=PAPER_FIGURES_DIR,
    criteria=criteria,
    data_type=data_type,
    chain=chain,
    species=species,
    figure_name=f"Supplementary_Figure_13_criteria={criteria}",
    layout=[[1, 2], [3]],
)
plot_figure(
    task="5.0_2",
    paper_figures_dir=PAPER_FIGURES_DIR,
    criteria=criteria,
    data_type=data_type,
    chain=chain,
    species=species,
    figure_name=f"Supplementary_Figure_14_criteria={criteria}",
    layout=[[1]],
    label=False,
)

# %% [markdown]
# ## Simplify figure filenames
# Remove parameter suffixes only when a single version of each figure exists

# %%
simplify_figure_names = True

if simplify_figure_names:
    figures = {}
    for svg in PAPER_FIGURES_DIR.glob("*.svg"):
        match = re.match(r"((?:(?:Supplementary|Intermediate)_)?Figure_\d+)_", svg.stem)
        if match:
            figures[svg.stem] = match.group(1)

    if len(figures) != len(set(figures.values())):
        raise ValueError("Multiple versions exist for the same figure.")

    renames = [
        (PAPER_FIGURES_DIR / f"{old}.{ext}", PAPER_FIGURES_DIR / f"{new}.{ext}")
        for old, new in figures.items()
        for ext in ("svg", "png", "pdf")
    ]

    for source, target in renames:
        if not source.is_file():
            raise FileNotFoundError(source)

    for source, target in renames:
        source.replace(target)
        if source.suffix == ".svg":
            print(f"Renamed {source.stem} to {target.stem}")
