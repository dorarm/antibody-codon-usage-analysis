# ---
# jupyter:
#   jupytext:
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
# ## Plot Comparison of Codon Frequencies From Multiple Sources


# %%
# %load_ext autoreload
# %autoreload 2

# %% tags=["parameters"]
upstream = None
product = None


# %%
import json
import logging
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from src import config, dask_config, dna_tables, utils, visualize
from src import process_oas_data as oas

# %%
to_display = False
to_sample = True
NUM_SOURCES_TO_SAMPLE = 3  # Limit pairwise comparisons to the first few sources to reduce computation time (clustering uses all sources)
FIGURES_DIR = Path(product["figures"])
stop_execution = False

# %% [markdown]
# ### For the germline case with sampling perform sampling and codon frequencies computing instead of using the direct codon frequencies

# %%
germline_with_sampling = False
if "sample_length" in globals():
    germline_with_sampling = True
    print(germline_with_sampling)

# %% [markdown]
# #### Connect to Dask cluster

# %%
# %%time
if germline_with_sampling:
    if data_type == "paired":
        cluster_profile = "sample_data_small"
    else:
        cluster_profile = "sample_data_large"
    client, cluster = dask_config.init_cluster(
        profile=cluster_profile
    )  # Note: this cluster profile also works good enough for the other uses in this notebook

    display(cluster)
    display(client)

# %% [markdown]
# #### Get the metadata of the antibody sequences data

# %%
if germline_with_sampling:
    upstream_tasks = [str(key) for key in upstream]
    assert len(upstream_tasks) == 1
    upstream_task = upstream_tasks[0]
    display(upstream_task)

# %%
if germline_with_sampling:
    df_meta_datasets = pd.read_parquet(
        Path(upstream[upstream_task]["df_meta_datasets_with_counts"])
    )
    display(df_meta_datasets)

# %%
if germline_with_sampling:
    display(len(df_meta_datasets))

# %%
if germline_with_sampling:
    display(df_meta_datasets["File path"][:5].values)

# %%
if germline_with_sampling:
    # Show one file for example
    display(pd.read_parquet(df_meta_datasets["File path"].values[0]))

# %%
if germline_with_sampling:
    num_data_units = len(df_meta_datasets)
    datasets_names = set(df_meta_datasets["dataset_name"])
    num_datasets = len(datasets_names)
    print(
        f"All {num_datasets} datasets: {datasets_names} include {num_data_units} files."
    )

# %%
if germline_with_sampling:
    df_meta_datasets = df_meta_datasets.reset_index(drop=True)
    num_seq_before_filtering = sum(df_meta_datasets["Total preprocessed sequences"])
    num_seq_after_filtering = sum(
        df_meta_datasets["Total preprocessed sequences after filtering"]
    )
    num_seq_filtered = num_seq_before_filtering - num_seq_after_filtering
    print(
        f"{num_seq_filtered:,} sequences were filtered:\n"
        f"All {num_datasets} datasets include {num_seq_before_filtering:,} sequences before filtering "
        f"and {num_seq_after_filtering:,} sequences after filtering."
    )

# %%
if germline_with_sampling:
    min_seqs = 5_000
    if num_seq_after_filtering < min_seqs:
        print(
            "Stopping notebook early with sys.exit(0): "
            "after filtering, there is not enough data for this task to continue. "
            f"num_seq_after_filtering={num_seq_after_filtering:,} "
            f"(required at least {min_seqs:,}). "
            "The remaining cells are being skipped intentionally."
        )
        # Create dummy products such that ploomber build won't fail
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        if "jsd" in product:
            with open(product["jsd"], "w") as f:
                json.dump({}, f)
        client.close()
        cluster.close()
        sys.exit(0)

# %% [markdown]
# #### Get the raw data with alignment sequences, to be able to compare each position of sequence-germline alignments

# %%
if germline_with_sampling:
    df_meta_datasets["File path raw"] = df_meta_datasets["File path"].apply(
        lambda path: path.replace("_processed", "_raw")
    )
    display(df_meta_datasets["File path raw"][:5].values)
    # Show one file for example
    display(pd.read_parquet(df_meta_datasets["File path raw"].values[0]))

# %% [markdown]
# #### Sample sequences from all datasets

# %%
if germline_with_sampling and to_display:
    display(df_meta_datasets["File path raw"][:5].values)

# %%
if germline_with_sampling and to_display:
    display(df_meta_datasets["Total preprocessed sequences after filtering"].sum())

# %%
if germline_with_sampling and to_display:
    display(df_meta_datasets["Total preprocessed sequences after filtering"])

# %%
if germline_with_sampling:
    num_samples = sample_length
    num_samples = min(num_samples, num_seq_after_filtering)
    print(num_samples)

# %%
# %%time
if germline_with_sampling:
    file_paths_list = df_meta_datasets["File path raw"].tolist()
    num_rows_per_file_list = df_meta_datasets[
        "Total preprocessed sequences after filtering"
    ].tolist()

    if to_display:
        display(file_paths_list[:5])
        display(num_rows_per_file_list[:5])

# %%
# %%time
if germline_with_sampling:
    sampled_sequences_dfs = utils.sample_rows_from_all_files(
        file_paths=file_paths_list,
        num_rows_per_file=num_rows_per_file_list,
        num_repetitions=1,
        num_samples=num_samples,
        random_seed_base=random_seed,
        client=client,
    )[0]
    if to_display:
        display(sampled_sequences_dfs[:5])

# %%
if germline_with_sampling and to_display:
    display(sampled_sequences_dfs["file_path"].values[:5])

# %% [markdown]
# ### Filter to keep only alignments with good quality scores

# %%
if germline_with_sampling:
    # Statistical support (E-values) thresholds
    V_SUPPORT_MAX = 1e-20
    J_SUPPORT_MAX = 1e-10

    # Alignment score thresholds
    V_SCORE_MIN = 250
    D_SCORE_MIN = 10
    J_SCORE_MIN = 60

    # Columns to inspect
    cols = [
        "v_support",
        "d_support",
        "j_support",
        "v_score",
        "d_score",
        "j_score",
        "v_identity",
        "d_identity",
        "j_identity",
    ]

    fig, axes = plt.subplots(len(cols), 1, figsize=(8, 4 * len(cols)))
    for ax, col in zip(axes, cols):
        data = sampled_sequences_dfs[col].dropna()

        if "support" in col:
            data = data[data > 0]
            ax.set_xscale("log")

        ax.hist(data, bins=50)
        ax.set_title(
            f"Distribution of {col}" + (" (log-scale)" if "support" in col else "")
        )
        ax.set_xlabel(col)
        ax.set_ylabel("Count")

    plt.tight_layout(h_pad=2.0)
    plt.subplots_adjust(bottom=0.12)
    plt.show()

# %%
if germline_with_sampling:

    def plot_categorical_distributions(df, columns):
        """For each column in `columns`, fills NaNs with the string 'NaN', counts values, and makes a standalone bar‐plot."""
        for col in columns:
            counts = df[col].value_counts(dropna=False)
            counts.index = ["NaN" if pd.isna(x) else x for x in counts.index]

            plt.figure(figsize=(6, 4))
            counts.plot(kind="bar")
            plt.xlabel(col)
            plt.ylabel("Count")
            plt.title(f"Distribution of {col}")
            plt.tight_layout()
            plt.show()

    cols = ["stop_codon", "vj_in_frame", "v_frameshift", "productive", "complete_vdj"]
    plot_categorical_distributions(sampled_sequences_dfs, cols)

# %%
if germline_with_sampling:
    # Define filters in order
    filters = [
        (lambda df: df["v_support"] < V_SUPPORT_MAX, "v_support < V_SUPPORT_MAX"),
        (lambda df: df["j_support"] < J_SUPPORT_MAX, "j_support < J_SUPPORT_MAX"),
        (lambda df: df["v_score"] > V_SCORE_MIN, "v_score > V_SCORE_MIN"),
        (lambda df: df["j_score"] > J_SCORE_MIN, "j_score > J_SCORE_MIN"),
        (lambda df: df["productive"], "productive == True"),
        (lambda df: df["stop_codon"] == False, "stop_codon == False"),
        (lambda df: df["vj_in_frame"], "vj_in_frame == True"),
        (lambda df: df["v_frameshift"] == False, "v_frameshift == False"),
    ]
    if chain == "heavy":
        filters.insert(
            4, (lambda df: df["d_score"] > D_SCORE_MIN, "d_score > D_SCORE_MIN")
        )

    # Apply the filters one by one
    filtered_sampled_sequences_dfs = sampled_sequences_dfs.copy()
    print(f"Initial rows: {len(filtered_sampled_sequences_dfs)}\n")

    for fn, name in filters:
        before = len(filtered_sampled_sequences_dfs)
        filtered_sampled_sequences_dfs = filtered_sampled_sequences_dfs[
            fn(filtered_sampled_sequences_dfs)
        ]
        after = len(filtered_sampled_sequences_dfs)
        dropped = before - after
        print(f"{name:30s} -> dropped {dropped:5d}  remaining {after:5d}")

    print(f"\nFinal rows after all filters: {len(filtered_sampled_sequences_dfs)}")

# %%
if germline_with_sampling:
    print(f"len before filtering: {len(sampled_sequences_dfs)}")

    sampled_sequences_dfs = sampled_sequences_dfs[
        (sampled_sequences_dfs["v_support"] < V_SUPPORT_MAX)
        & (sampled_sequences_dfs["j_support"] < J_SUPPORT_MAX)
        & (sampled_sequences_dfs["v_score"] > V_SCORE_MIN)
        & (
            (sampled_sequences_dfs["d_score"] > D_SCORE_MIN)
            if chain == "heavy"
            else True
        )
        & (sampled_sequences_dfs["j_score"] > J_SCORE_MIN)
        & (sampled_sequences_dfs["productive"])
        & (sampled_sequences_dfs["stop_codon"] == False)
        & (sampled_sequences_dfs["vj_in_frame"])
        & (sampled_sequences_dfs["v_frameshift"] == False)
    ]

    print(f"len after filtering: {len(sampled_sequences_dfs)}")

# %%
if germline_with_sampling and len(sampled_sequences_dfs) < 0.1 * sample_length:
    print(
        "Stopping notebook early with sys.exit(0): "
        "after filtering, there is not enough data for this task to continue. "
        f"len(sampled_sequences_dfs)={len(sampled_sequences_dfs):,} "
        f"(required at least {0.1 * sample_length:,}). "
        "The remaining cells are being skipped intentionally."
    )
    # Create dummy products such that ploomber build won't fail
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    if "jsd" in product:
        with open(product["jsd"], "w") as f:
            json.dump({}, f)
    client.close()
    cluster.close()
    sys.exit(0)

# %% [markdown]
# #### Process all alignment sequences to be in frame

# %%
if germline_with_sampling:
    diff_len_rows = sampled_sequences_dfs[
        sampled_sequences_dfs["sequence_alignment"].apply(len)
        != sampled_sequences_dfs["germline_alignment"].apply(len)
    ]
    assert diff_len_rows.empty, (
        f"Mismatched lengths in some rows:\n{diff_len_rows.head()}"
    )

# %%
if germline_with_sampling:
    # Identify sequences containing any invalid characters (not acgtn-)
    mask = sampled_sequences_dfs["sequence_alignment"].str.contains(
        r"[^acgtn-]", case=False, regex=True
    )

    # Get the invalid sequences from the "sequence_alignment" column
    invalid_rows = sampled_sequences_dfs.loc[mask, "sequence_alignment"]

    # Assert that no invalid sequences exist; show only the first 5 if the assertion fails
    assert invalid_rows.empty, (
        f"Invalid sequences found (first 5): {invalid_rows.head(5).tolist()}"
    )

# %%
if germline_with_sampling:
    (
        sampled_sequences_dfs["sequence_alignment_in_frame"],
        sampled_sequences_dfs["sequence_alignment_in_frame_aa"],
    ) = oas.process_sequences_in_frame(
        sequences=sampled_sequences_dfs.sequence_alignment,
        sequences_aa=sampled_sequences_dfs.sequence_alignment_aa,
        remove_gaps=False,
    )
    if to_display:
        display(sampled_sequences_dfs["sequence_alignment_in_frame"][:5])
        display(sampled_sequences_dfs["sequence_alignment_in_frame_aa"][:5])

# %%
if germline_with_sampling:
    # Identify sequences containing any invalid characters (not acgtn-)
    mask = sampled_sequences_dfs["germline_alignment"].str.contains(
        r"[^acgtn-]", case=False, regex=True
    )

    # Get the invalid sequences from the "germline_alignment" column
    invalid_rows = sampled_sequences_dfs.loc[mask, "germline_alignment"]

    # Allow a small number of sequences with characters other than acgtn-,
    # but fail if there are more than 10
    max_allowed_invalid = 10
    n_invalid = len(invalid_rows)
    if not invalid_rows.empty:
        logging.warning(
            "Found %d germline sequences containing characters other than A/C/G/T/N/-. "
            "First 5 sequences: %s",
            n_invalid,
            invalid_rows.head(5).tolist(),
        )

    assert n_invalid <= max_allowed_invalid, (
        f"Found too many germline sequences containing characters other than A/C/G/T/N/-: {n_invalid}. "
        f"Allowed at most {max_allowed_invalid}. "
        f"First 5 sequences: {invalid_rows.head(5).tolist()}"
    )

    if not invalid_rows.empty:
        # Exclude those rows from the dataframe
        sampled_sequences_dfs = sampled_sequences_dfs.loc[~mask].copy()
        print(
            f"Excluded {n_invalid} rows containing characters other than A/C/G/T/N/-."
        )

# %%
if germline_with_sampling:
    (
        sampled_sequences_dfs["germline_alignment_in_frame"],
        sampled_sequences_dfs["germline_alignment_in_frame_aa"],
    ) = oas.process_sequences_in_frame(
        sequences=sampled_sequences_dfs.germline_alignment,
        sequences_aa=sampled_sequences_dfs.germline_alignment_aa,
        remove_gaps=False,
    )
    if to_display:
        display(sampled_sequences_dfs["germline_alignment_in_frame"][:5])
        display(sampled_sequences_dfs["germline_alignment_in_frame_aa"][:5])

# %%
if germline_with_sampling:
    sampled_sequences_dfs = utils.preprocess_sequence_germline_alignment_in_frame(
        sampled_sequences_dfs
    )
    display(sampled_sequences_dfs)

# %% [markdown]
# #### Compute codon counts

# %%
# %%time
if germline_with_sampling:
    fig_dir = FIGURES_DIR / "codon_classification_alignment_stats"
    visualize.plot_codon_classification_stats(
        sampled_sequences_dfs["sequence_alignment"],
        sampled_sequences_dfs["germline_alignment"],
        dir_path=fig_dir,
        process_only_silent_mutations=False,
    )

# %%
# %%time
if germline_with_sampling:
    seqs = sampled_sequences_dfs["sequence_alignment_in_frame"]
    seqs_germline = sampled_sequences_dfs["germline_alignment_in_frame"]

    fig_dir = FIGURES_DIR / "codon_classification_alignment_in_frame_stats"
    sampling_method = "semi_no_overlap"
    print(f"Sampling method is {sampling_method}")
    t0 = perf_counter()
    visualize.plot_codon_classification_stats(
        seqs,
        seqs_germline,
        process_only_silent_mutations=process_only_silent_mutations,
        compute_pvalues=True,
        sampling_method=sampling_method,
        client=client,
        dir_path=fig_dir,
    )
    dt = perf_counter() - t0
    now = datetime.now()
    print(
        f"[{now:%Y-%m-%d %H:%M:%S}] Finished plot_codon_classification_stats() with sampling_method={sampling_method} after {dt:.2f} s ({dt / 60:.2f} m, {dt / 3600:.2f} h)"
    )

    if not (sequence_part == "full" and germline_part == "full"):
        (
            seqs_matches,
            seqs_mismatches,
            germs_matches,
            germs_mismatches,
            num_list_same_codons_in_percent,
        ) = utils.split_sequences_by_matches_and_mismatches_in_germline_alignment(
            seqs,
            seqs_germline,
            process_only_silent_mutations=process_only_silent_mutations,
        )

        if sequence_part == "full":
            # Do nothing
            source_value_1 = "antibodies"
        elif sequence_part == "alignment_matches":
            seqs = seqs_matches
            source_value_1 = "antibodies (matches)"
        elif sequence_part == "alignment_mismatches":
            seqs = seqs_mismatches
            source_value_1 = "antibodies (mismatches)"
        elif sequence_part == "alignment_matches_germline":
            seqs = germs_matches
            source_value_1 = "germline (matches)"
        elif sequence_part == "alignment_mismatches_germline":
            seqs = germs_mismatches
            source_value_1 = "germline (mismatches)"
        else:
            raise ValueError

        if germline_part == "full":
            # Do nothing
            source_value_2 = "germline"
        elif germline_part == "alignment_matches":
            seqs_germline = germs_matches
            source_value_2 = "germline (matches)"
        elif germline_part == "alignment_mismatches":
            seqs_germline = germs_mismatches
            source_value_2 = "germline (mismatches)"
        elif germline_part == "alignment_matches_sequence":
            seqs_germline = seqs_matches
            source_value_2 = "antibodies (matches)"
        elif germline_part == "alignment_mismatches_sequence":
            seqs_germline = seqs_mismatches
            source_value_2 = "antibodies (mismatches)"
        else:
            raise ValueError

    else:  # sequence_part = "full" and germline_part = "full"
        source_value_1 = "antibodies"
        source_value_2 = "germline"

    # Preprocess to remove gaps ('---' codons) and 'N'
    seqs = utils.preprocess_sequences(seqs)

    # Get codon sequences
    # Concatenate all DNA sequences into one long string
    seqs = "".join(seqs)

    # Get codon counts
    codon_counts = Counter(dna_tables.nt_seq2codon_seq_list(seqs))
    codon_counts = utils.process_codons_counter(codon_counts)

    display(codon_counts)

# %%
# %%time
if germline_with_sampling:
    # Preprocess to remove gaps ('---' codons) and 'N'
    seqs_germline = utils.preprocess_sequences(seqs_germline)

    # Get codon sequences
    # Concatenate all DNA sequences into one long string
    seqs_germline = "".join(seqs_germline)

    # Get codon counts
    codon_counts_germline = Counter(dna_tables.nt_seq2codon_seq_list(seqs_germline))
    codon_counts_germline = utils.process_codons_counter(codon_counts_germline)

    display(codon_counts_germline)

# %%
if germline_with_sampling:
    display(len(codon_counts))

# %% [markdown]
# #### Compute codon frequencies

# %%
if germline_with_sampling:
    pd.set_option("display.max_rows", None)
    pd.set_option("display.precision", 20)

# %%
if germline_with_sampling:
    df_codon_counts_sequence = utils.convert_codons_counter_to_detailed_dataframe(
        codon_counts
    )
    display(df_codon_counts_sequence)

# %%
if germline_with_sampling:
    df_codon_counts_germline = utils.convert_codons_counter_to_detailed_dataframe(
        codon_counts_germline
    )
    display(df_codon_counts_germline)

# %%
if germline_with_sampling:
    df_codon_counts_sequence = utils.process_codons_detailed_dataframe(
        df_codon_counts_sequence
    )
    display(df_codon_counts_sequence)

# %%
if germline_with_sampling:
    df_codon_counts_germline = utils.process_codons_detailed_dataframe(
        df_codon_counts_germline
    )
    display(df_codon_counts_germline)

# %%
if germline_with_sampling:
    df_codon_counts_sequence["aa"] = df_codon_counts_sequence["aa"].replace(
        dna_tables.AA_2_NAME
    )
    df_codon_counts_germline["aa"] = df_codon_counts_germline["aa"].replace(
        dna_tables.AA_2_NAME
    )

# %%
if germline_with_sampling:
    total_number_of_codons = df_codon_counts_sequence["count"].sum()
    print(f"Sequences - total number of codons: {total_number_of_codons:,}")
    total_number_of_codons_germline = df_codon_counts_germline["count"].sum()
    print(f"Germlines - total number of codons: {total_number_of_codons_germline:,}")

# %%
if germline_with_sampling:
    print(df_codon_counts_sequence["frequency"].sum())
    print(df_codon_counts_germline["frequency"].sum())

# %%
if germline_with_sampling:
    print(
        df_codon_counts_sequence.groupby("aa")["frequency_in_aa"].transform(
            lambda x: x.sum()
        )
    )
    print(
        df_codon_counts_germline.groupby("aa")["frequency_in_aa"].transform(
            lambda x: x.sum()
        )
    )

# %%
if germline_with_sampling:
    df_codon_counts_computed_for_germline_with_sampling = [
        df_codon_counts_sequence,
        df_codon_counts_germline,
    ]

# %% [markdown]
# #### Close Dask cluster

# %%
# %%time
if germline_with_sampling:
    client.close()
    cluster.close()

# %% [markdown]
# ### Get codon frequencies (for all tasks besides germline with sampling)

# %%
upstream_keys = list(upstream.keys())
first_upstream_key = upstream_keys[0]
is_upstream_grid = "*" in first_upstream_key
if is_upstream_grid:
    # The upstream is a grid and the comparison is by some criteria
    upstream_dict = upstream[first_upstream_key]
else:
    upstream_dict = upstream

upstream_tasks = list(upstream_dict.keys())
upstream_tasks

# %%
if (
    len(upstream_tasks) == 1
    and upstream_tasks[0] == "2.2-compute-antibody-codon-frequencies"
):
    # Add dummy task of computing germline antibody sequences
    upstream_tasks.append(upstream_tasks[0])
    print("Upstream tasks:")
    print(upstream_tasks)

# %%
if is_upstream_grid:
    criteria_name, criteria_val = utils.extract_criteria(product["nb"])
    assert criteria_val is None
    print(f"Criteria name: {criteria_name}")

    criteria_values = []
    for upstream_task in upstream_tasks:
        upstream_task_dict = upstream_dict[upstream_task]
        if criteria_name == "genome":
            criteria_values.append(
                utils.extract_criteria(upstream_task_dict["nb"], position="middle")[0]
            )
        else:
            criteria_values.append(utils.extract_criteria(upstream_task_dict["nb"])[1])
    print("Criteria values:")
    print(criteria_values)
else:
    criteria_name = "dummy_name"

# %%
if is_upstream_grid and len(upstream_tasks) == 1 and len(criteria_values) == 1:
    print(
        "Stopping notebook early with sys.exit(0). "
        "The remaining cells are being skipped intentionally."
    )
    stop_execution = True
    # Create dummy products such that ploomber build won't fail
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    if "jsd" in product:
        with open(product["jsd"], "w") as f:
            json.dump({}, f)
    sys.exit(0)

# %%
pd.set_option("display.max_rows", None)
pd.set_option("display.precision", 20)

# %%
source_values = []
df_codon_counts = []
df_meta_datasets_or_file_paths = []
for task_idx, upstream_task in enumerate(upstream_tasks):
    upstream_task_dict = upstream_dict[upstream_task]

    if "genome" in upstream_task:
        source_value = "genome"
        value_name = "df"
    elif "protein-family" in upstream_task:
        protein_family = upstream_task.split("-")[5]
        source_value = f"{protein_family} protein family"
        value_name = "df"
    else:
        if is_upstream_grid or task_idx == 0:
            if germline_with_sampling:
                source_value = source_value_1
            else:
                source_value = "antibodies"
                value_name = "df"
        elif task_idx == 1:
            if germline_with_sampling:
                source_value = source_value_2
            else:
                source_value = "germline"
                value_name = "df_germline"
        else:
            raise ValueError

    if is_upstream_grid:
        source_value = f"{criteria_values[task_idx]}_{source_value}"

    source_values.append(source_value)

    if germline_with_sampling:
        print("Codon counts and frequencies computed for germline with sampling task.")
        df_codon_counts.append(
            df_codon_counts_computed_for_germline_with_sampling[task_idx]
        )
    else:
        df_codon_counts.append(pd.read_parquet(Path(upstream_task_dict[value_name])))

    if "dummy_column" in df_codon_counts[-1].columns:
        # Stop notebook execution since the DataFrame has dummy column (to avoid failure of ploomber build)
        print(
            "Stopping notebook early with sys.exit(0). "
            "The remaining cells are being skipped intentionally."
        )
        stop_execution = True
        # Create dummy products such that ploomber build won't fail
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        if "jsd" in product:
            with open(product["jsd"], "w") as f:
                json.dump({}, f)
        sys.exit(0)

    if "df_meta_datasets_with_counts" in upstream_task_dict:
        tmp_df_meta_datasets = pd.read_parquet(
            Path(upstream_task_dict["df_meta_datasets_with_counts"])
        )

        num_data_units = len(tmp_df_meta_datasets)
        datasets_names = set(tmp_df_meta_datasets["dataset_name"])
        num_datasets = len(datasets_names)
        print(
            f"All {num_datasets} datasets: {datasets_names} include {num_data_units} files."
        )

        tmp_df_meta_datasets = tmp_df_meta_datasets.reset_index(drop=True)
        num_seq_before_filtering = sum(
            tmp_df_meta_datasets["Total preprocessed sequences"]
        )
        num_seq_after_filtering = sum(
            tmp_df_meta_datasets["Total preprocessed sequences after filtering"]
        )
        num_seq_filtered = num_seq_before_filtering - num_seq_after_filtering
        print(
            f"{num_seq_filtered:,} sequences were filtered:\n"
            f"All {num_datasets} datasets include {num_seq_before_filtering:,} sequences before filtering "
            f"and {num_seq_after_filtering:,} sequences after filtering."
        )

        min_seqs = 5_000
        if num_seq_after_filtering < min_seqs:
            print(
                "Stopping notebook early with sys.exit(0): "
                "after filtering, there is not enough data for this task to continue. "
                f"num_seq_after_filtering={num_seq_after_filtering:,} "
                f"(required at least {min_seqs:,}). "
                "The remaining cells are being skipped intentionally."
            )
            # Create dummy products such that ploomber build won't fail
            FIGURES_DIR.mkdir(parents=True, exist_ok=True)
            if "jsd" in product:
                with open(product["jsd"], "w") as f:
                    json.dump({}, f)
            sys.exit(0)

        df_meta_datasets_or_file_paths.append(tmp_df_meta_datasets)
    elif "df_cds" in upstream_task_dict:
        df_meta_datasets_or_file_paths.append([str(Path(upstream_task_dict["df_cds"]))])
    else:
        df_meta_datasets_or_file_paths.append(None)

print("Sources:")
print(source_values)
if to_display:
    display(df_codon_counts[:5])
    display(df_meta_datasets_or_file_paths[:5])

# %%
pd.reset_option("display.max_rows")
pd.reset_option("display.precision")

# %%
# %%time
df_codon_counts = [
    utils.process_codons_detailed_dataframe(df) for df in df_codon_counts
]

if to_display:
    display(df_codon_counts[:5])

# %%
# %%time
for df in df_codon_counts:
    df["aa"] = df["aa"].replace(dna_tables.AA_2_NAME)

if to_display:
    display(df_codon_counts[:5])

# %%
assert all(df.index.equals(df_codon_counts[0].index) for df in df_codon_counts)
assert all(df["aa"].equals(df_codon_counts[0]["aa"]) for df in df_codon_counts)
assert all(df["codon"].equals(df_codon_counts[0]["codon"]) for df in df_codon_counts)

# %%
# %%time
# Generate all unique pairs of sources
df_sources_pairs = utils.generate_source_combinations_dataframe(source_values)

if to_display:
    display(df_sources_pairs[:5])

# %%
for pair_idx, row in df_sources_pairs.iterrows():
    source1_idx = row["sources_pair_idx"][0]
    source2_idx = row["sources_pair_idx"][1]
    assert all(df_codon_counts[source1_idx].index == df_codon_counts[source2_idx].index)
    assert all(df_codon_counts[source1_idx].aa == df_codon_counts[source2_idx].aa)
    assert all(df_codon_counts[source1_idx].codon == df_codon_counts[source2_idx].codon)

# %%
# Add a 'source' column to distinguish between the DataFrames
for df, source_value in zip(df_codon_counts, source_values):
    df["source"] = source_value

if to_display:
    display(df_codon_counts[:5])

# %%
# %%time
# Concatenate the dataframes vertically
dfs_codon_counts_combined_pairs = []
for pair_idx, row in df_sources_pairs.iterrows():
    source1_idx = row["sources_pair_idx"][0]
    source2_idx = row["sources_pair_idx"][1]
    dfs_codon_counts_combined_pairs.append(
        pd.concat(
            [
                df_codon_counts[source1_idx],
                df_codon_counts[source2_idx],
            ],
            ignore_index=True,
        )
    )

if to_display:
    display(dfs_codon_counts_combined_pairs[:5])

# %% [markdown]
# ### Convert the DataFrames to show also details about amino acids

# %%
df_aa_counts = [
    utils.convert_processed_codons_detailed_dataframe_to_amino_acids_detailed_dataframe(
        df
    )
    for df in df_codon_counts
]

if to_display:
    display(df_aa_counts[:5])

# %%
assert all(df.index.equals(df_aa_counts[0].index) for df in df_aa_counts)
assert all(df["aa"].equals(df_aa_counts[0]["aa"]) for df in df_aa_counts)
assert all(df["codon"].equals(df_aa_counts[0]["codon"]) for df in df_aa_counts)

# %%
# Add a 'source' column to distinguish between the DataFrames
for df, source_value in zip(df_aa_counts, source_values):
    df["source"] = source_value

if to_display:
    display(df_aa_counts[:5])

# %%
# %%time
# Concatenate the dataframes vertically
dfs_codon_counts_combined_pairs_aa = []
for pair_idx, row in df_sources_pairs.iterrows():
    source1_idx = row["sources_pair_idx"][0]
    source2_idx = row["sources_pair_idx"][1]
    dfs_codon_counts_combined_pairs_aa.append(
        pd.concat(
            [
                df_aa_counts[source1_idx],
                df_aa_counts[source2_idx],
            ],
            ignore_index=True,
        )
    )

if to_display:
    display(dfs_codon_counts_combined_pairs_aa[:5])

# %% [markdown]
# ### Cluster codon frequencies of all sources


# %%
len_sources = len(source_values)
source_labels = [source.replace("_slash_", "/") for source in source_values]
fig_axis_size_clustering = 10 + 10 * (len_sources // 10)
if to_display:
    display(fig_axis_size_clustering)

# %%
distance_types = utils.DISTANCE_TYPES
distance_labels = [visualize.get_formatted_distance_type(dt) for dt in distance_types]
criteria_list = ["frequency", "frequency_in_aa", "frequency_in_aa_normalized_by_max"]

# %%
# %%time
# Hierarchically-clustering
fig_dir = FIGURES_DIR / "codon_frequencies_hierarchically_clustering"

for criteria in criteria_list:
    visualize.plot_hierarchically_clustering(
        data_sources_dfs=df_codon_counts,
        variable=criteria,
        sources_labels=source_labels,
        source_type="codon",
        figure_size=(fig_axis_size_clustering, 20),
        dendrogram_ratio=(0.2, 0.1),
        dir_path=fig_dir,
    )

# %% [markdown]
# ### Cluster codon frequencies of all sources, using distances


# %%
skip_plot = len(source_labels) <= 2
skip_plot

# %%
# %%time
# Hierarchically-clustering
fig_dir = FIGURES_DIR / "codon_frequencies_distance_or_correlation_clustering"
if not skip_plot:
    for criteria in criteria_list:
        visualize.plot_hierarchically_clustering_using_distances(
            data_sources_dfs=df_codon_counts,
            variable=criteria,
            criteria=criteria_name,
            sources_labels=source_labels,
            source_type="codon",
            distance_types=distance_types,
            distance_labels=distance_labels,
            dendrogram_ratio=(
                0.000001,
                0.000001,
            ),  # Effectively removes it but keeps the order
            dir_path=fig_dir,
        )

# %% [markdown]
# ### Cluster amino acid frequencies of all sources


# %%
# %%time
# Hierarchically-clustering
fig_dir = FIGURES_DIR / "aa_frequencies_clustering"

for criteria in ["frequency"]:
    visualize.plot_hierarchically_clustering(
        data_sources_dfs=df_aa_counts,
        variable=criteria,
        sources_labels=source_labels,
        source_type="aa",
        figure_size=(fig_axis_size_clustering, 8),
        dendrogram_ratio=(0.2, 0.2),
        dir_path=fig_dir,
    )

# %% [markdown]
# ### Cluster amino acid frequencies of all sources, using distances


# %%
# %%time
# Hierarchically-clustering
fig_dir = FIGURES_DIR / "aa_frequencies_distance_or_correlation_clustering"

if not skip_plot:
    for criteria in ["frequency"]:
        visualize.plot_hierarchically_clustering_using_distances(
            data_sources_dfs=df_aa_counts,
            variable=criteria,
            criteria=criteria_name,
            sources_labels=source_labels,
            source_type="aa",
            distance_types=distance_types,
            distance_labels=distance_labels,
            dendrogram_ratio=(
                0.000001,
                0.000001,
            ),  # Effectively removes it but keeps the order
            dir_path=fig_dir,
        )

# %% [markdown]
# ### Sample datasets to compute p-values significance (for the forwarding comparisons of counts/frequencies; not relevant for germline_with_sampling case)

# %%
if stop_execution:
    df_sources_pairs = pd.DataFrame()

# %%
# %%time
if to_sample and (len_sources > NUM_SOURCES_TO_SAMPLE):
    print(
        f"From now on showing plots of only {NUM_SOURCES_TO_SAMPLE} out of {len_sources} sources."
    )
    source_values = source_values[:NUM_SOURCES_TO_SAMPLE]
    print(source_values)
    df_sources_pairs = utils.generate_source_combinations_dataframe(source_values)

    df_codon_counts = df_codon_counts[:NUM_SOURCES_TO_SAMPLE]
    df_aa_counts = df_aa_counts[:NUM_SOURCES_TO_SAMPLE]
    df_meta_datasets_or_file_paths = df_meta_datasets_or_file_paths[
        :NUM_SOURCES_TO_SAMPLE
    ]

    # Concatenate the dataframes vertically
    dfs_codon_counts_combined_pairs = []
    for pair_idx, row in df_sources_pairs.iterrows():
        source1_idx = row["sources_pair_idx"][0]
        source2_idx = row["sources_pair_idx"][1]
        dfs_codon_counts_combined_pairs.append(
            pd.concat(
                [
                    df_codon_counts[source1_idx],
                    df_codon_counts[source2_idx],
                ],
                ignore_index=True,
            )
        )

    dfs_codon_counts_combined_pairs_aa = []
    for pair_idx, row in df_sources_pairs.iterrows():
        source1_idx = row["sources_pair_idx"][0]
        source2_idx = row["sources_pair_idx"][1]
        dfs_codon_counts_combined_pairs_aa.append(
            pd.concat(
                [
                    df_aa_counts[source1_idx],
                    df_aa_counts[source2_idx],
                ],
                ignore_index=True,
            )
        )

    if to_display:
        display(df_sources_pairs)

# %% [markdown]
# ### Compute codon counts for randomly sampled sequences

# %%
if not germline_with_sampling and to_display:
    display(
        [len(df) if df is not None else None for df in df_meta_datasets_or_file_paths]
    )

# %%
if (
    not germline_with_sampling
    and type(df_meta_datasets_or_file_paths[0]) is pd.DataFrame
    and to_display
):
    display(df_meta_datasets_or_file_paths[0]["File path"][:5].values)

# %%
if (
    not germline_with_sampling
    and type(df_meta_datasets_or_file_paths[0]) is pd.DataFrame
    and to_display
):
    display(
        df_meta_datasets_or_file_paths[0][
            "Total preprocessed sequences after filtering"
        ].sum()
    )

# %%
if (
    not germline_with_sampling
    and type(df_meta_datasets_or_file_paths[0]) is pd.DataFrame
    and to_display
):
    display(
        df_meta_datasets_or_file_paths[0][
            "Total preprocessed sequences after filtering"
        ]
    )

# %%
if not germline_with_sampling:
    num_repetitions = config.NUM_RANDOMIZATION_REPETITIONS_HIGH
    num_samples = config.NUM_SEQUENCES_PER_SAMPLE

# %%
if not germline_with_sampling:
    file_paths_list = []
    num_rows_per_file_list = []
    for df, source_value in zip(df_meta_datasets_or_file_paths, source_values):
        if "genome" in source_value or "protein family" in source_value:
            file_paths_list.append(df)
            num_rows_per_file_list.append([len(pd.read_parquet(df))])
        elif "germline" in source_value or "antibodies" in source_value:
            file_paths_list.append(df["File path"].tolist())
            num_rows_per_file_list.append(
                df["Total preprocessed sequences after filtering"].tolist()
            )
        else:
            file_paths_list.append(None)
            num_rows_per_file_list.append(None)

    if to_display:
        display(file_paths_list[:5])
        display(num_rows_per_file_list[:5])

# %%
if not germline_with_sampling and stop_execution:
    source_values = []
    df_sources_pairs = pd.DataFrame()

# %% [markdown]
# ### Connect to Dask cluster

# %%
# %%time
if not germline_with_sampling and not stop_execution:
    if any(
        ("antibodies" in source or "germline" in source) for source in source_values
    ):
        if data_type == "paired":
            cluster_profile = "sample_data_small"
        else:
            cluster_profile = "sample_data_large"
    else:
        cluster_profile = "sample_data_small"
    client, cluster = dask_config.init_cluster(
        profile=cluster_profile
    )  # Note: this cluster profile also works good enough for the other uses in this notebook
    display(cluster)
    display(client)

# %%
# %%time
if not germline_with_sampling and not stop_execution:
    sampled_sources_dfs = [
        utils.sample_rows_from_all_files(
            file_paths=file_paths,
            num_rows_per_file=num_rows_per_file,
            num_repetitions=1,
            num_samples=num_samples,
            client=client,
        )
        if file_paths is not None
        else None
        for file_paths, num_rows_per_file in zip(
            file_paths_list, num_rows_per_file_list
        )
    ]

    if to_display:
        display(sampled_sources_dfs[0][:5])

# %%
if not germline_with_sampling and to_display:
    display(sampled_sources_dfs[1][:5])

# %%
if not germline_with_sampling and (
    not stop_execution
    and type(sampled_sources_dfs[0][0]) is pd.DataFrame
    and ("file_path" in sampled_sources_dfs[0][0].columns and to_display)
):
    display(sampled_sources_dfs[0][0]["file_path"].values[:5])

# %% [markdown]
# ### Close Dask cluster

# %%
# %%time
if not germline_with_sampling and not stop_execution:
    client.close()
    cluster.close()

# %% [markdown]
# ### Shuffle and sample the rows of the two sources

# %%
# %%time
if not germline_with_sampling:
    sampled_sources_pairs_dfs_shuffled1 = []
    sampled_sources_pairs_dfs_shuffled2 = []
    for pair_idx, row in df_sources_pairs.iterrows():
        source1_idx = row["sources_pair_idx"][0]
        source2_idx = row["sources_pair_idx"][1]
        source1 = row["sources_pair"][0]
        source2 = row["sources_pair"][1]

        if "genome" in source1 or "protein family" in source1:
            source1_columns = ["seq", "seq_aa"]
        elif "germline" in source1:
            source1_columns = ["germline_in_frame", "germline_in_frame_aa"]
        elif "antibodies" in source1:
            source1_columns = ["sequence_in_frame", "sequence_in_frame_aa"]
        else:
            raise ValueError

        if "genome" in source2 or "protein family" in source2:
            source2_columns = ["seq", "seq_aa"]
        elif "germline" in source2:
            source2_columns = ["germline_in_frame", "germline_in_frame_aa"]
        elif "antibodies" in source2:
            source2_columns = ["sequence_in_frame", "sequence_in_frame_aa"]
        else:
            raise ValueError

        (
            sampled_sources_pair_dfs_shuffled1,
            sampled_sources_pair_dfs_shuffled2,
        ) = utils.repeat_shuffle_and_sample(
            sampled_sources_dfs[source1_idx],
            source1_columns,
            sampled_sources_dfs[source2_idx],
            source2_columns,
            total_rows=num_samples,
            num_repetitions=num_repetitions,
            num_samples=num_samples,
        )

        sampled_sources_pairs_dfs_shuffled1.append(sampled_sources_pair_dfs_shuffled1)
        sampled_sources_pairs_dfs_shuffled2.append(sampled_sources_pair_dfs_shuffled2)

    if to_display:
        display(sampled_sources_pairs_dfs_shuffled1[0][:5])
        display(sampled_sources_pairs_dfs_shuffled2[0][:5])


# %% [markdown]
# ### Compute total count number for the sampled sequences


# %%
if not germline_with_sampling:

    def compute_codon_counts(df):
        # Concatenate all DNA sequences into one long string
        combined_sequences = df.str.cat()
        return Counter(dna_tables.nt_seq2codon_seq_list(combined_sequences))

    def get_processed_codon_counts(sequences: pd.Series) -> Counter:
        codon_counts = compute_codon_counts(sequences)
        codon_counts = utils.process_codons_counter(codon_counts)
        return codon_counts


# %%
# %%time
if not germline_with_sampling:
    sampled_sources_codon_counts = []
    for source_idx, source_value in enumerate(source_values):
        if "genome" in source_value or "protein family" in source_value:
            source_column = "seq"
        elif "germline" in source_value:
            source_column = "germline_in_frame"
        elif "antibodies" in source_value:
            source_column = "sequence_in_frame"
        else:
            raise ValueError

        # Get codon counts for each DataFrame
        sampled_source_codon_counts = [
            get_processed_codon_counts(df[source_column])
            for df in sampled_sources_dfs[source_idx]
        ]

        sampled_sources_codon_counts.append(sampled_source_codon_counts)

    if to_display:
        display(sampled_sources_codon_counts[0][:5])

# %%
if not germline_with_sampling and to_display:
    display(len(sampled_sources_codon_counts[0][0]))

# %%
# %%time
if not germline_with_sampling:
    sampled_sources_pairs_dfs_shuffled1_codon_counts = []
    sampled_sources_pairs_dfs_shuffled2_codon_counts = []
    for pair_idx, row in df_sources_pairs.iterrows():
        source1_idx = row["sources_pair_idx"][0]
        source2_idx = row["sources_pair_idx"][1]
        source1 = row["sources_pair"][0]
        source2 = row["sources_pair"][1]

        # Get codon counts for each DataFrame
        sampled_sources_pair_dfs_shuffled1_codon_counts = [
            get_processed_codon_counts(df["seq"])
            for df in sampled_sources_pairs_dfs_shuffled1[pair_idx]
        ]

        sampled_sources_pairs_dfs_shuffled1_codon_counts.append(
            sampled_sources_pair_dfs_shuffled1_codon_counts
        )

        sampled_sources_pair_dfs_shuffled2_codon_counts = [
            get_processed_codon_counts(df["seq"])
            for df in sampled_sources_pairs_dfs_shuffled2[pair_idx]
        ]

        sampled_sources_pairs_dfs_shuffled2_codon_counts.append(
            sampled_sources_pair_dfs_shuffled2_codon_counts
        )

    if to_display:
        display(sampled_sources_pairs_dfs_shuffled1_codon_counts[0][:5])
        display(sampled_sources_pairs_dfs_shuffled2_codon_counts[0][:5])

# %%
if not germline_with_sampling and to_display:
    display(len(sampled_sources_pairs_dfs_shuffled1_codon_counts[0][0]))

# %%
if not germline_with_sampling and to_display:
    display(len(sampled_sources_pairs_dfs_shuffled2_codon_counts[0][0]))

# %% [markdown]
# ### Convert the Counters to DataFrames and add new columns:
# - `codon`
# All codons
# - `count`
# Count for each codon
# - `frequency`
# Normalization from count number to frequency
# - `aa`
# The relevant amino acid for each codon
# - `frequency_in_aa`
# Frequency within each amino acid. It is a normalization within each amino acid codon group, such that the sum of frequencies within each group is 1.
# - `frequency_in_aa_normalized_by_max`
# Normalization of the frequency within each amino acid by the maximum frequency within each amino acid. It is a normalization within each amino acid codon group, such that the most prevalent codon (the "preferred" one) always gets the number 1.
#
# *DataFrame ordered lexicographically by codon*

# %%
# %%time
if not germline_with_sampling:
    df_sampled_sources_codon_counts = []
    for source_idx, _ in enumerate(source_values):
        df_sampled_source_codon_counts = [
            utils.convert_codons_counter_to_detailed_dataframe(sampled_counts)
            for sampled_counts in sampled_sources_codon_counts[source_idx]
        ]
        df_sampled_source_codon_counts = [
            utils.process_codons_detailed_dataframe(df)
            for df in df_sampled_source_codon_counts
        ]

        df_sampled_sources_codon_counts.append(df_sampled_source_codon_counts)

    if to_display:
        display(df_sampled_sources_codon_counts[0][:5])

# %%
# %%time
if not germline_with_sampling:
    df_sampled_sources_pairs_dfs_shuffled1_codon_counts = []
    df_sampled_sources_pairs_dfs_shuffled2_codon_counts = []
    for pair_idx, _ in df_sources_pairs.iterrows():
        df_sampled_sources_pair_dfs_shuffled1_codon_counts = [
            utils.convert_codons_counter_to_detailed_dataframe(sampled_counts)
            for sampled_counts in sampled_sources_pairs_dfs_shuffled1_codon_counts[
                pair_idx
            ]
        ]
        df_sampled_sources_pair_dfs_shuffled1_codon_counts = [
            utils.process_codons_detailed_dataframe(df)
            for df in df_sampled_sources_pair_dfs_shuffled1_codon_counts
        ]

        df_sampled_sources_pairs_dfs_shuffled1_codon_counts.append(
            df_sampled_sources_pair_dfs_shuffled1_codon_counts
        )

        df_sampled_sources_pair_dfs_shuffled2_codon_counts = [
            utils.convert_codons_counter_to_detailed_dataframe(sampled_counts)
            for sampled_counts in sampled_sources_pairs_dfs_shuffled2_codon_counts[
                pair_idx
            ]
        ]
        df_sampled_sources_pair_dfs_shuffled2_codon_counts = [
            utils.process_codons_detailed_dataframe(df)
            for df in df_sampled_sources_pair_dfs_shuffled2_codon_counts
        ]

        df_sampled_sources_pairs_dfs_shuffled2_codon_counts.append(
            df_sampled_sources_pair_dfs_shuffled2_codon_counts
        )

    if to_display:
        display(df_sampled_sources_pairs_dfs_shuffled1_codon_counts[0][:5])
        display(df_sampled_sources_pairs_dfs_shuffled2_codon_counts[0][:5])

# %%
# %%time
# Show statistics of each source pair
if not germline_with_sampling and to_display:
    list_index = 0
    for pair_idx, row in df_sources_pairs.iterrows():
        source1_idx = row["sources_pair_idx"][0]
        source2_idx = row["sources_pair_idx"][1]
        source1 = row["sources_pair"][0]
        source2 = row["sources_pair"][1]

        print(f"Statistics for 1st source ({source1}) in the pair:")

        total_number_of_source1_codons = df_codon_counts[source1_idx]["count"].sum()
        print(f"Total number of codons: {total_number_of_source1_codons:,}")

        total_number_of_sampled_source1_codons = df_sampled_sources_codon_counts[
            source1_idx
        ][list_index]["count"].sum()
        print(
            f"Total number of codons (sampled; list index = {list_index}): {total_number_of_sampled_source1_codons:,}"
        )

        print(f"Statistics for 2nd source ({source2}) in the pair:")

        total_number_of_source2_codons = df_codon_counts[source2_idx]["count"].sum()
        print(f"Total number of codons: {total_number_of_source2_codons:,}")

        total_number_of_sampled_source2_codons = df_sampled_sources_codon_counts[
            source2_idx
        ][list_index]["count"].sum()
        print(
            f"Total number of codons (sampled; list index = {list_index}): {total_number_of_sampled_source2_codons:,}"
        )

        print(
            f"Statistics for the sampled shuffled sequences (list index = {list_index}):"
        )

        total_number_of_codons_sampled_shuffled1 = (
            df_sampled_sources_pairs_dfs_shuffled1_codon_counts[pair_idx][list_index][
                "count"
            ].sum()
        )
        print(
            f"Total number of codons (shuffled1): {total_number_of_codons_sampled_shuffled1:,}"
        )
        total_number_of_codons_sampled_shuffled2 = (
            df_sampled_sources_pairs_dfs_shuffled2_codon_counts[pair_idx][list_index][
                "count"
            ].sum()
        )
        print(
            f"Total number of codons (shuffled2): {total_number_of_codons_sampled_shuffled2:,}"
        )

# %%
if not germline_with_sampling and to_display:
    display(df_sampled_sources_codon_counts[0][list_index]["frequency"].sum())

# %%
if not germline_with_sampling and to_display:
    display(
        df_sampled_sources_pairs_dfs_shuffled1_codon_counts[0][list_index][
            "frequency"
        ].sum()
    )

# %%
if not germline_with_sampling and to_display:
    display(
        df_sampled_sources_pairs_dfs_shuffled2_codon_counts[0][list_index][
            "frequency"
        ].sum()
    )

# %%
if not germline_with_sampling and to_display:
    display(
        df_sampled_sources_codon_counts[0][list_index]
        .groupby("aa")["frequency_in_aa"]
        .transform(lambda x: x.sum())
    )

# %%
if not germline_with_sampling and to_display:
    display(
        df_sampled_sources_pairs_dfs_shuffled1_codon_counts[0][list_index]
        .groupby("aa")["frequency_in_aa"]
        .transform(lambda x: x.sum())
    )

# %%
if not germline_with_sampling and to_display:
    display(
        df_sampled_sources_pairs_dfs_shuffled2_codon_counts[0][list_index]
        .groupby("aa")["frequency_in_aa"]
        .transform(lambda x: x.sum())
    )

# %% [markdown]
# ### Convert the DataFrames to show also details about amino acids

# %%
# %%time
if not germline_with_sampling:
    df_sampled_sources_aa_counts = []
    for df_sampled_source_codon_counts in df_sampled_sources_codon_counts:
        df_sampled_source_aa_counts = [
            utils.convert_processed_codons_detailed_dataframe_to_amino_acids_detailed_dataframe(
                df
            )
            for df in df_sampled_source_codon_counts
        ]

        df_sampled_sources_aa_counts.append(df_sampled_source_aa_counts)

    if to_display:
        display(df_sampled_sources_aa_counts[0][:5])

# %%
# %%time
if not germline_with_sampling:
    df_sampled_sources_pairs_dfs_shuffled1_aa_counts = []
    for (
        df_sampled_sources_pair_dfs_shuffled1_codon_counts
    ) in df_sampled_sources_pairs_dfs_shuffled1_codon_counts:
        df_sampled_sources_pair_dfs_shuffled1_aa_counts = [
            utils.convert_processed_codons_detailed_dataframe_to_amino_acids_detailed_dataframe(
                df
            )
            for df in df_sampled_sources_pair_dfs_shuffled1_codon_counts
        ]

        df_sampled_sources_pairs_dfs_shuffled1_aa_counts.append(
            df_sampled_sources_pair_dfs_shuffled1_aa_counts
        )

    if to_display:
        display(df_sampled_sources_pairs_dfs_shuffled1_aa_counts[0][:5])

# %%
# %%time
if not germline_with_sampling:
    df_sampled_sources_pairs_dfs_shuffled2_aa_counts = []
    for (
        df_sampled_sources_pair_dfs_shuffled2_codon_counts
    ) in df_sampled_sources_pairs_dfs_shuffled2_codon_counts:
        df_sampled_sources_pair_dfs_shuffled2_aa_counts = [
            utils.convert_processed_codons_detailed_dataframe_to_amino_acids_detailed_dataframe(
                df
            )
            for df in df_sampled_sources_pair_dfs_shuffled2_codon_counts
        ]

        df_sampled_sources_pairs_dfs_shuffled2_aa_counts.append(
            df_sampled_sources_pair_dfs_shuffled2_aa_counts
        )

    if to_display:
        display(df_sampled_sources_pairs_dfs_shuffled2_aa_counts[0][:5])

# %%
if not germline_with_sampling and to_display:
    display(df_sampled_sources_aa_counts[0][list_index]["frequency"].sum())

# %%
if not germline_with_sampling and to_display:
    display(
        df_sampled_sources_pairs_dfs_shuffled1_aa_counts[0][list_index][
            "frequency"
        ].sum()
    )

# %%
if not germline_with_sampling and to_display:
    display(
        df_sampled_sources_pairs_dfs_shuffled2_aa_counts[0][list_index][
            "frequency"
        ].sum()
    )


# %% [markdown]
# ### Compute empirical p-values


# %%
if not germline_with_sampling:

    def compute_empirical_p_value(
        pair_idx: int,
        df_sources_pair: pd.Series,
        dfs_observed: list,
        dfs_sampled: list,
        dfs_shuffled1: list,
        dfs_shuffled2: list,
        criteria: str,
        distance_type: str,
    ) -> float | None:
        if germline_with_sampling:
            return None

        print(f"criteria: {criteria}, distance_type: {distance_type}")
        observed_pairs_distances = []
        sampled_pairs_distances = []
        sampled_shuffled_pairs_distances = []
        p_values_using_observed = []
        p_values_using_sampled = []
        source1_idx = df_sources_pair["sources_pair_idx"][0]
        source2_idx = df_sources_pair["sources_pair_idx"][1]

        # Calculate distances
        # Observed
        observed_pair_distance = utils.compute_distance(
            x=dfs_observed[source1_idx],
            y=dfs_observed[source2_idx],
            criteria=criteria,
            distance_type=distance_type,
        )

        observed_pairs_distances.append(observed_pair_distance)

        # Sampled
        sampled_pair_distance = [
            utils.compute_distance(
                x=df1, y=df2, criteria=criteria, distance_type=distance_type
            )
            for df1, df2 in zip(dfs_sampled[source1_idx], dfs_sampled[source2_idx])
        ]

        sampled_pairs_distances.append(sampled_pair_distance)

        # Shuffled (sampled)
        assert len(dfs_shuffled1[pair_idx]) == num_repetitions
        assert len(dfs_shuffled2[pair_idx]) == num_repetitions
        sampled_shuffled_pair_distance = [
            utils.compute_distance(
                x=df1, y=df2, criteria=criteria, distance_type=distance_type
            )
            for df1, df2 in zip(dfs_shuffled1[pair_idx], dfs_shuffled2[pair_idx])
        ]
        print(f"observed_pair_distance: {observed_pair_distance}")
        print(f"sampled_pair_distance: {sampled_pair_distance}")

        sampled_shuffled_pairs_distances.append(sampled_shuffled_pair_distance)

        # Calculate the empirical p-value
        if distance_type in ["euclidean", "manhattan", "kl", "jsd"]:
            p_value_using_observed = (
                np.sum(
                    np.array(sampled_shuffled_pair_distance) >= observed_pair_distance
                )
                / num_repetitions
            )
            p_value_using_sampled = (
                np.sum(
                    np.array(sampled_shuffled_pair_distance) >= sampled_pair_distance
                )
                / num_repetitions
            )
        elif distance_type in ["pearson", "spearman"]:
            p_value_using_observed = (
                np.sum(
                    np.array(sampled_shuffled_pair_distance) <= observed_pair_distance
                )
                / num_repetitions
            )
            p_value_using_sampled = (
                np.sum(
                    np.array(sampled_shuffled_pair_distance) <= sampled_pair_distance
                )
                / num_repetitions
            )
        else:
            raise ValueError

        p_values_using_observed.append(p_value_using_observed)
        p_values_using_sampled.append(p_value_using_sampled)

        if to_display:
            print(f"Observed {distance_type} distance: {observed_pair_distance}")
            [
                print(
                    f"Sampled {distance_type} distance of index #{idx}: {sampled_pair_distance[idx]}"
                )
                for idx in range(len(sampled_pair_distance))
            ]
            [
                print(
                    f"Shuffled (sampled) {distance_type} distance of index #{idx}: {sampled_shuffled_pair_distance[idx]}"
                )
                for idx in range(len(sampled_shuffled_pair_distance))
            ]
            print(f"P-value (using observed): {p_value_using_observed}")
            print(f"P-value (using sampled): {p_value_using_sampled}")

        return p_value_using_observed


# %%
# %%time
if not germline_with_sampling:
    empirical_p_values_codon_frequencies = []
    for pair_idx, row in df_sources_pairs.iterrows():
        print(row)
        # Nested dictionary to store empirical p-values
        empirical_p_values = {
            criteria: {
                distance_type: compute_empirical_p_value(
                    pair_idx,
                    row,
                    df_codon_counts,
                    df_sampled_sources_codon_counts,
                    df_sampled_sources_pairs_dfs_shuffled1_codon_counts,
                    df_sampled_sources_pairs_dfs_shuffled2_codon_counts,
                    criteria,
                    distance_type,
                )
                for distance_type in distance_types
            }
            for criteria in criteria_list
        }
        empirical_p_values_codon_frequencies.append(empirical_p_values)

    if to_display:
        display(empirical_p_values_codon_frequencies[:5])

# %%
if not germline_with_sampling:
    display(empirical_p_values_codon_frequencies[:5])

# %%
# %%time
if not germline_with_sampling:
    empirical_p_values_aa_frequencies = []
    for pair_idx, row in df_sources_pairs.iterrows():
        print(row)
        # Nested dictionary to store empirical p-values
        empirical_p_values_aa = {
            criteria: {
                distance_type: compute_empirical_p_value(
                    pair_idx,
                    row,
                    df_aa_counts,
                    df_sampled_sources_aa_counts,
                    df_sampled_sources_pairs_dfs_shuffled1_aa_counts,
                    df_sampled_sources_pairs_dfs_shuffled2_aa_counts,
                    criteria,
                    distance_type,
                )
                for distance_type in distance_types
            }
            for criteria in ["frequency"]
        }
        empirical_p_values_aa_frequencies.append(empirical_p_values_aa)

    if to_display:
        display(empirical_p_values_aa_frequencies[:5])


# %% [markdown]
# ### Comparison: plot codon counts


# %%
def plot_and_save_frequencies(
    df_sources_pairs: pd.DataFrame,
    df_counts: list[pd.DataFrame],
    variable: str,
    level: str,
) -> tuple[list[plt.Figure], list[dict]]:
    """Plot and save codon or amino acid frequencies.

    Args:
        df_sources_pairs: DataFrame containing pairs of sources to compare.
        df_counts: List of DataFrames containing codon or amino acid counts for each source.
        variable: The name of the variable to plot (e.g., 'frequency', 'count').
        level: 'codon' or 'aa' to specify the level of frequency to plot.

    Returns:
        List of generated matplotlib figures.
        List of distances dictionaries.
    """
    # Replace 'count' with 'counts' and 'frequency' with 'frequencies'
    fig_dir = f"{level}_{variable}".replace("count", "counts").replace(
        "frequency", "frequencies"
    )

    fig_dir_path = FIGURES_DIR / fig_dir
    fig_dir_path.mkdir(parents=True, exist_ok=True)

    figures = []
    distances_list = []
    for pair_idx, row in df_sources_pairs.iterrows():
        source1 = row["sources_pair"][0]
        source2 = row["sources_pair"][1]
        source1_idx = row["sources_pair_idx"][0]
        source2_idx = row["sources_pair_idx"][1]

        # Compute distance
        distances = {
            distance_type: utils.compute_distance(
                df_counts[source1_idx],
                df_counts[source2_idx],
                criteria=variable,
                distance_type=distance_type,
            )
            for distance_type in distance_types
        }
        distances_list.append(distances)

        # Compute p-value
        # Empirical p-value (calculated by permutation test with the distances)
        if germline_with_sampling:
            empirical_p_values = {}
        elif level == "codon":
            empirical_p_values = {
                distance_type: compute_empirical_p_value(
                    pair_idx,
                    row,
                    df_codon_counts,
                    df_sampled_sources_codon_counts,
                    df_sampled_sources_pairs_dfs_shuffled1_codon_counts,
                    df_sampled_sources_pairs_dfs_shuffled2_codon_counts,
                    criteria=variable,
                    distance_type=distance_type,
                )
                for distance_type in distance_types
            }
        else:
            empirical_p_values = {
                distance_type: compute_empirical_p_value(
                    pair_idx,
                    row,
                    df_aa_counts,
                    df_sampled_sources_aa_counts,
                    df_sampled_sources_pairs_dfs_shuffled1_aa_counts,
                    df_sampled_sources_pairs_dfs_shuffled2_aa_counts,
                    criteria=variable,
                    distance_type=distance_type,
                )
                for distance_type in distance_types
            }

        # Create annotation text
        chosen_distance = "jsd"
        chosen_distance_label = visualize.get_formatted_distance_type(chosen_distance)
        annotation_text = f"{chosen_distance_label} = {distances[chosen_distance]:.4g}"

        if not germline_with_sampling:
            field_separate_space = "    "
            annotation_text += f"{field_separate_space}{visualize.format_p_value(empirical_p_values[chosen_distance], num_repetitions=num_repetitions)}"

        # Plot the figure
        fig = visualize.plot_frequencies(
            df_counts[source1_idx][["codon", variable, "aa"]]
            if level == "codon"
            else df_counts[source1_idx][["aa", variable]],
            df_counts[source2_idx][["codon", variable, "aa"]]
            if level == "codon"
            else df_counts[source2_idx][["aa", variable]],
            source1=source1,
            source2=source2,
            variable=variable,
            level=level,
            annotation_text=annotation_text,
            dir_path=str(fig_dir_path),
            additional_fig_name=f"pair_idx={pair_idx}",
        )
        figures.append(fig)

        display(fig)

    return figures, distances_list


# %%
# %%time
fig_codon_counts, _ = plot_and_save_frequencies(
    df_sources_pairs=df_sources_pairs,
    df_counts=df_codon_counts,
    variable="count",
    level="codon",
)


# %% [markdown]
# ### Comparison: plot codon frequencies

# %%
# %%time
fig_codon_frequencies, _ = plot_and_save_frequencies(
    df_sources_pairs=df_sources_pairs,
    df_counts=df_codon_counts,
    variable="frequency",
    level="codon",
)

# %%
# %%time
fig_codon_frequencies_in_aa, _ = plot_and_save_frequencies(
    df_sources_pairs=df_sources_pairs,
    df_counts=df_codon_counts,
    variable="frequency_in_aa",
    level="codon",
)

# %%
# %%time
(
    fig_codon_frequencies_in_aa_normalized_by_max,
    fig_codon_distances_in_aa_normalized_by_max,
) = plot_and_save_frequencies(
    df_sources_pairs=df_sources_pairs,
    df_counts=df_codon_counts,
    variable="frequency_in_aa_normalized_by_max",
    level="codon",
)

# %% [markdown]
# ### Save the JSD (only of frequency_in_aa_normalized_by_max; only for non-grid tasks)

# %%
# Save the JSD distance to a JSON file
if not is_upstream_grid:
    with open(product["jsd"], "w") as f:
        json.dump({"jsd": fig_codon_distances_in_aa_normalized_by_max[0]["jsd"]}, f)

# %% [markdown]
# ### Comparison: plot amino acid counts

# %%
# %%time
fig_aa_counts, _ = plot_and_save_frequencies(
    df_sources_pairs=df_sources_pairs,
    df_counts=df_aa_counts,
    variable="count",
    level="aa",
)

# %% [markdown]
# ### Comparison: plot amino acid frequencies

# %%
# %%time
fig_aa_frequencies, _ = plot_and_save_frequencies(
    df_sources_pairs=df_sources_pairs,
    df_counts=df_aa_counts,
    variable="frequency",
    level="aa",
)

# %% [markdown]
# ### Plot lines of preferred codons (using frequency_in_aa_normalized_by_max as indication for that, similarly to CAI)

# %%
# %%time
fig_dir = FIGURES_DIR / "codon_frequencies_in_aa_normalized_by_max_lines"

fig_codon_frequencies_in_aa_normalized_by_max_lines = []
for pair_idx, row in df_sources_pairs.iterrows():
    source1 = row["sources_pair"][0]
    source2 = row["sources_pair"][1]
    unique_sources = dfs_codon_counts_combined_pairs[pair_idx]["source"].unique()
    assert source1 == unique_sources[0]
    assert source2 == unique_sources[1]
    source1_idx = row["sources_pair_idx"][0]
    source2_idx = row["sources_pair_idx"][1]

    # Compute ENC for each source
    enc1 = utils.calculate_enc(df_codon_counts[source1_idx][["codon", "count"]])
    enc2 = utils.calculate_enc(df_codon_counts[source2_idx][["codon", "count"]])

    fig = visualize.plot_preferred_codons_line_graph(
        dfs_codon_counts_combined_pairs[pair_idx],
        variable="frequency_in_aa_normalized_by_max",
        to_sort=True,
        sort_by="source",
        title="Preference profile of codons based on CAI weights",
        source1=source1,
        source2=source2,
        enc1=enc1,
        enc2=enc2,
        dir_path=str(fig_dir),
        additional_fig_name=f"pair_idx={pair_idx}",
    )
    fig_codon_frequencies_in_aa_normalized_by_max_lines.append(fig)

fig_codon_frequencies_in_aa_normalized_by_max_lines

# %% [markdown]
# ### Plot again, but now sort both according to the preferred codons (such that the x-axis codons now aren't the same for both, thus we use numbers instead of codon names)

# %%
# %%time
fig_dir = FIGURES_DIR / "codon_frequencies_in_aa_normalized_by_max_lines_sorted"

fig_codon_frequencies_in_aa_normalized_by_max_lines_sorted = []
for pair_idx, row in df_sources_pairs.iterrows():
    source1 = row["sources_pair"][0]
    source2 = row["sources_pair"][1]
    unique_sources = dfs_codon_counts_combined_pairs[pair_idx]["source"].unique()
    assert source1 == unique_sources[0]
    assert source2 == unique_sources[1]
    source1_idx = row["sources_pair_idx"][0]
    source2_idx = row["sources_pair_idx"][1]

    # Compute ENC for each source
    enc1 = utils.calculate_enc(df_codon_counts[source1_idx][["codon", "count"]])
    enc2 = utils.calculate_enc(df_codon_counts[source2_idx][["codon", "count"]])

    fig = visualize.plot_preferred_codons_line_graph(
        dfs_codon_counts_combined_pairs[pair_idx],
        variable="frequency_in_aa_normalized_by_max",
        to_sort=True,
        sort_by="both",
        title="Preference profile of codons based on CAI weights",
        source1=source1,
        source2=source2,
        enc1=enc1,
        enc2=enc2,
        dir_path=str(fig_dir),
        additional_fig_name=f"pair_idx={pair_idx}",
    )
    fig_codon_frequencies_in_aa_normalized_by_max_lines_sorted.append(fig)
