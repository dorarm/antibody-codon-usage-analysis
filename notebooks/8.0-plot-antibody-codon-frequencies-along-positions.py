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
# ## Plot Antibody Codon Frequencies Along Positions


# %%
# %load_ext autoreload
# %autoreload 2

# %% tags=["parameters"]
upstream = None
product = None


# %%
import random
import sys
import time
from collections import Counter
from pathlib import Path

import codonbias as cb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from Bio import AlignIO, SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from dask.distributed import Client, Future, wait
from IPython.display import display
from matplotlib.ticker import MultipleLocator

from src import config, dask_config, dna_tables, utils, visualize
from src import process_oas_data as oas
from src.dna_tables import CODON_2_AA

# %% [markdown]
# ### Connect to Dask cluster

# %%
# %%time
to_display = False
stop_execution = False

if data_type == "paired":
    cluster_profile = "sample_data_small"
else:
    cluster_profile = "sample_data_large"
client, cluster = dask_config.init_cluster(profile=cluster_profile)

display(cluster)
display(client)

# %% [markdown]
# ### Get the metadata of the antibody sequences data

# %%
upstream_tasks = [str(key) for key in upstream]
assert len(upstream_tasks) == 1
upstream_task = upstream_tasks[0]
upstream_task

# %%
df_meta_datasets = pd.read_parquet(
    Path(upstream[upstream_task]["df_meta_datasets_with_counts"])
)
df_meta_datasets

# %%
len(df_meta_datasets)

# %%
df_meta_datasets["File path"][:5].values

# %%
num_data_units = len(df_meta_datasets)
datasets_names = set(df_meta_datasets["dataset_name"])
num_datasets = len(datasets_names)
print(f"All {num_datasets} datasets: {datasets_names} include {num_data_units} files.")


# %%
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
num_samples = config.NUM_SEQUENCES_PER_SAMPLE_HIGH
min_seqs = num_samples
if num_seq_after_filtering < min_seqs:
    print(
        "Stopping notebook early with sys.exit(0): "
        "after filtering, there is not enough data for this task to continue. "
        f"num_seq_after_filtering={num_seq_after_filtering:,} "
        f"(required at least {min_seqs:,}). "
        "The remaining cells are being skipped intentionally."
    )
    # Create dummy products such that ploomber build won't fail
    FIGURES_DIR = Path(product["figures"])
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if "sampled_sequences" in product:
        input_fasta_file = Path(product["sampled_sequences"])
        input_fasta_file.parent.mkdir(parents=True, exist_ok=True)
        with open(input_fasta_file, "w") as f:
            f.write(">dummy\nN\n")

    if "sampled_sequences_aa" in product:
        input_fasta_file_aa = Path(product["sampled_sequences_aa"])
        input_fasta_file_aa.parent.mkdir(parents=True, exist_ok=True)
        with open(input_fasta_file_aa, "w") as f:
            f.write(">dummy\nX\n")

    if "aligned_sampled_sequences" in product:
        output_fasta_file = Path(product["aligned_sampled_sequences"])
        output_fasta_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_fasta_file, "w") as f:
            f.write(">dummy\nX\n")

    if "aligned_sampled_sequences_aa" in product:
        output_fasta_file_aa = Path(product["aligned_sampled_sequences_aa"])
        output_fasta_file_aa.parent.mkdir(parents=True, exist_ok=True)
        with open(output_fasta_file_aa, "w") as f:
            f.write(">dummy\nX\n")

    if "aligned_sampled_sequences_regions" in product:
        output_fasta_file = Path(product["aligned_sampled_sequences_regions"])
        output_fasta_file.mkdir(parents=True, exist_ok=True)

    if "aligned_sampled_sequences_aa_regions" in product:
        output_fasta_file_aa = Path(product["aligned_sampled_sequences_aa_regions"])
        output_fasta_file_aa.mkdir(parents=True, exist_ok=True)

    client.close()
    cluster.close()
    sys.exit(0)

# %%
assert num_samples <= num_seq_after_filtering
num_samples

# %%
# Show one file for example
pd.read_parquet(df_meta_datasets["File path"].values[0])

# %% [markdown]
# ### Sample sequences from all datasets

# %%
if to_display:
    display(df_meta_datasets["File path"][:5].values)

# %%
if to_display:
    display(df_meta_datasets["Total preprocessed sequences after filtering"].sum())

# %%
if to_display:
    display(df_meta_datasets["Total preprocessed sequences after filtering"])

# %%
# %%time
file_paths_list = df_meta_datasets["File path"].tolist()
num_rows_per_file_list = df_meta_datasets[
    "Total preprocessed sequences after filtering"
].tolist()

if to_display:
    display(file_paths_list[:5])
    display(num_rows_per_file_list[:5])

# %%
# %%time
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
if to_display:
    sampled_sequences_dfs.info(memory_usage="deep")

# %%
if to_display:
    display(sampled_sequences_dfs["file_path"].values[:5])

# %% [markdown]
# ### Filter to keep only productive sequences with complete v(d)j region

# %%
len(sampled_sequences_dfs)

# %%
# Filter to keep only productive sequences (if requested)
if "productive" in sampled_sequences_dfs.columns and productive_complete_vdj:
    if len(sampled_sequences_dfs[sampled_sequences_dfs["productive"] == True]) > 0:
        sampled_sequences_dfs = sampled_sequences_dfs[
            sampled_sequences_dfs["productive"] == True
        ].reset_index(drop=True)
    else:
        # if len(.) = 0 don't filter just to keep the notebook running such that ploomber build won't fail
        print("Execution stopped.")
        stop_execution = True
else:
    if productive_complete_vdj:
        print("Execution stopped.")
        stop_execution = True

# Filter to keep only complete_vdj sequences (if requested)
if "complete_vdj" in sampled_sequences_dfs.columns and productive_complete_vdj:
    if len(sampled_sequences_dfs[sampled_sequences_dfs["complete_vdj"] == True]) > 0:
        sampled_sequences_dfs = sampled_sequences_dfs[
            sampled_sequences_dfs["complete_vdj"] == True
        ].reset_index(drop=True)
    else:
        # if len(.) = 0 don't filter just to keep the notebook running such that ploomber build won't fail
        stop_execution = True
else:
    if productive_complete_vdj:
        print("Execution stopped.")
        stop_execution = True

if to_display:
    display(sampled_sequences_dfs[:5])

# %%
if (
    "complete_vdj" in sampled_sequences_dfs.columns
    and productive_complete_vdj
    and not stop_execution
):
    assert sampled_sequences_dfs["complete_vdj"].all()
if (
    "productive" in sampled_sequences_dfs.columns
    and productive_complete_vdj
    and not stop_execution
):
    assert sampled_sequences_dfs["productive"].all()

# %%
len(sampled_sequences_dfs)

# %%
min_seqs = 1_000
if len(sampled_sequences_dfs) < min_seqs or stop_execution == True:
    print(
        "Stopping notebook early with sys.exit(0): "
        "after filtering, there is not enough data for this task to continue. "
        f"len(sampled_sequences_dfs)={len(sampled_sequences_dfs):,} "
        f"(required at least {min_seqs:,}). "
        "The remaining cells are being skipped intentionally."
    )
    # Create dummy products such that ploomber build won't fail
    FIGURES_DIR = Path(product["figures"])
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if "sampled_sequences" in product:
        input_fasta_file = Path(product["sampled_sequences"])
        input_fasta_file.parent.mkdir(parents=True, exist_ok=True)
        with open(input_fasta_file, "w") as f:
            f.write(">dummy\nN\n")

    if "sampled_sequences_aa" in product:
        input_fasta_file_aa = Path(product["sampled_sequences_aa"])
        input_fasta_file_aa.parent.mkdir(parents=True, exist_ok=True)
        with open(input_fasta_file_aa, "w") as f:
            f.write(">dummy\nX\n")

    if "aligned_sampled_sequences" in product:
        output_fasta_file = Path(product["aligned_sampled_sequences"])
        output_fasta_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_fasta_file, "w") as f:
            f.write(">dummy\nX\n")

    if "aligned_sampled_sequences_aa" in product:
        output_fasta_file_aa = Path(product["aligned_sampled_sequences_aa"])
        output_fasta_file_aa.parent.mkdir(parents=True, exist_ok=True)
        with open(output_fasta_file_aa, "w") as f:
            f.write(">dummy\nX\n")

    if "aligned_sampled_sequences_regions" in product:
        output_fasta_file = Path(product["aligned_sampled_sequences_regions"])
        output_fasta_file.mkdir(parents=True, exist_ok=True)

    if "aligned_sampled_sequences_aa_regions" in product:
        output_fasta_file_aa = Path(product["aligned_sampled_sequences_aa_regions"])
        output_fasta_file_aa.mkdir(parents=True, exist_ok=True)

    client.close()
    cluster.close()
    sys.exit(0)

# %%
len_seqs = sampled_sequences_dfs["sequence_in_frame_aa"].apply(len)
print(
    f"Minimum amino acid sequence length: {min(len_seqs)}\nMaximum amino acid sequence length: {max(len_seqs)}"
)


# %% [markdown]
# ### Align sequences using ANARCI (IMGT numbering)

# %%
# %%time
if msa_type == "anarci":
    # Use multiple sequence alignment (MSA) according to ANARCI (IMGT positions)
    (
        df_numbered_sequences_in_frame_aa,
        sequences_numbered_aa,
        sequences_numbered,
    ) = oas.process_sequences_numbering(
        anarci_numbering_sequences_aa=sampled_sequences_dfs["ANARCI_numbering"],
        sequences=sampled_sequences_dfs["sequence_in_frame"],
        sequences_aa=sampled_sequences_dfs["sequence_in_frame_aa"],
        dtype="string",
    )

    display(df_numbered_sequences_in_frame_aa)
    display(sequences_numbered_aa[:5])
    display(sequences_numbered[:5])

# %% [markdown]
# ### Filter to keep only sequences with complete v(d)j region also in the ANARCI numbering (sometimes they are not complete although the sequences are)

# %%
if msa_type == "anarci":
    # Create a boolean mask where True indicates the values in the specific DataFrame column match the corresponding values in the list
    mask = sampled_sequences_dfs["sequence_in_frame_aa"].eq(sequences_numbered_aa)

    # Filter the DataFrame using the mask, dropping rows where the value doesn't match
    sampled_sequences_dfs = sampled_sequences_dfs[mask]

    # Simultaneously, filter the other lists and DataFrame to remove values that don't match
    df_numbered_sequences_in_frame_aa = df_numbered_sequences_in_frame_aa[mask]
    sequences_numbered_aa = [
        value for value, m in zip(sequences_numbered_aa, mask) if m
    ]
    sequences_numbered = [value for value, m in zip(sequences_numbered, mask) if m]

    display(sampled_sequences_dfs)
    display(df_numbered_sequences_in_frame_aa)
    display(sequences_numbered_aa[:5])
    display(sequences_numbered[:5])

# %%
if msa_type == "anarci" and sampled_sequences_dfs.empty:
    client.close()
    cluster.close()
    raise ValueError("No sequences remain after ANARCI filtering.")

# %%
if msa_type == "anarci":
    assert (
        sequences_numbered_aa == sampled_sequences_dfs["sequence_in_frame_aa"].tolist()
    )
    assert sequences_numbered == sampled_sequences_dfs["sequence_in_frame"].tolist()

# %%
len(sampled_sequences_dfs)

# %%
if msa_type == "anarci":
    display(len(sequences_numbered_aa))

# %%
if msa_type == "anarci":
    observed_columns = df_numbered_sequences_in_frame_aa.columns.tolist()
    display(observed_columns)

# %%
if msa_type == "anarci":
    display(len(observed_columns))

# %%
if msa_type == "anarci":
    imgt_regions_positions = {
        "FR1": {"start_pos": "1", "end_pos": "26T"},
        "CDR1": {"start_pos": "27", "end_pos": "38T"},
        "FR2": {"start_pos": "39", "end_pos": "55T"},
        "CDR2": {"start_pos": "56", "end_pos": "65T"},
        "FR3": {"start_pos": "66", "end_pos": "104T"},
        "CDR3": {"start_pos": "105", "end_pos": "117T"},
        "FR4": {"start_pos": "118", "end_pos": "128T"},
    }
    display(imgt_regions_positions)

# %%
regions = ["All"]
if msa_type == "anarci":
    regions += list(imgt_regions_positions.keys())
else:
    # Split to NUM_PARTS parts (since we don't know the exact IMGT parts)
    NUM_PARTS = 7
    regions += [f"region_{i}" for i in range(NUM_PARTS)]
regions

# %%
if msa_type == "anarci":

    def get_region_observed_cols(region: str, observed_columns: list):
        # Get region columns based on IMGT-numbering
        ordered_imgt_numbering_cols = oas.get_imgt_numbering(output="columns")

        # Find the indices of the start and end values of the relevant region
        region_start_idx = np.where(
            ordered_imgt_numbering_cols == imgt_regions_positions[region]["start_pos"]
        )[0]
        region_end_idx = np.where(
            ordered_imgt_numbering_cols == imgt_regions_positions[region]["end_pos"]
        )[0]
        if len(region_start_idx) == 0 or len(region_end_idx) == 0:
            raise ValueError(f"Region bounds not found for {region}")

        # Get the values between the start and end indices
        region_cols = ordered_imgt_numbering_cols[
            region_start_idx[0] : region_end_idx[0] + 1
        ]
        region_observed_columns = [
            col for col in region_cols if col in observed_columns
        ]
        return region_observed_columns


# %%
if msa_type == "anarci":

    def df_aa2codon(sequences, df_sequences_aa):
        # Convert to codons
        df_numbered_sequences_codons = oas.df_aa2codon(
            sequences=sequences,
            df_aa=df_sequences_aa,
            dtype="string",
        )

        # Replace None values with "---" (3 gaps)
        df_numbered_sequences_codons = df_numbered_sequences_codons.fillna("---")

        return df_numbered_sequences_codons


# %%
if msa_type == "anarci":
    df_numbered_sequences_in_frame_codons = df_aa2codon(
        sequences_numbered, df_numbered_sequences_in_frame_aa
    )
    display(df_numbered_sequences_in_frame_codons)

# %%
if msa_type == "anarci":
    # Replace None values with "-" (1 gap of amino acid)
    df_numbered_sequences_in_frame_aa = df_numbered_sequences_in_frame_aa.fillna("-")

    # Concatenate all amino acids in each row into a single sequence
    numbered_sequences_in_frame_aa = df_numbered_sequences_in_frame_aa.apply(
        lambda row: "".join(row), axis=1
    ).tolist()

    display(numbered_sequences_in_frame_aa[:5])

# %%
if msa_type == "anarci":
    # Concatenate all codons in each row into a single sequence
    numbered_sequences_in_frame_codons = df_numbered_sequences_in_frame_codons.apply(
        lambda row: "".join(row), axis=1
    ).tolist()

    display(numbered_sequences_in_frame_codons[:5])

# %%
if msa_type == "anarci":
    # Save all relevant sequences as FASTA files
    def save_as_fasta(include_input=True, include_output=True):
        # Input sequences
        if include_input:
            # Convert DataFrame to a list of SeqRecord objects
            seq_records = [
                SeqRecord(Seq(seq), id=str(index))
                for index, seq in enumerate(sampled_sequences_dfs["sequence_in_frame"])
            ]
            seq_aa_records = [
                SeqRecord(Seq(seq_aa), id=str(index))
                for index, seq_aa in enumerate(
                    sampled_sequences_dfs["sequence_in_frame_aa"]
                )
            ]

            # Write to a FASTA file
            input_fasta_file = Path(product["sampled_sequences"])
            input_fasta_file.parent.mkdir(parents=True, exist_ok=True)
            input_fasta_file_aa = Path(product["sampled_sequences_aa"])
            input_fasta_file_aa.parent.mkdir(parents=True, exist_ok=True)
            SeqIO.write(seq_records, input_fasta_file, "fasta")
            SeqIO.write(seq_aa_records, input_fasta_file_aa, "fasta")

        # Output sequences (aligned using ANARCI)
        if include_output:
            # Convert DataFrame to a list of SeqRecord objects
            seq_records = [
                SeqRecord(Seq(seq), id=str(index))
                for index, seq in enumerate(numbered_sequences_in_frame_codons)
            ]
            seq_aa_records = [
                SeqRecord(Seq(seq_aa), id=str(index))
                for index, seq_aa in enumerate(numbered_sequences_in_frame_aa)
            ]

            # Write to a FASTA file
            output_fasta_file = Path(product["aligned_sampled_sequences"])
            output_fasta_file.parent.mkdir(parents=True, exist_ok=True)
            output_fasta_file_aa = Path(product["aligned_sampled_sequences_aa"])
            output_fasta_file_aa.parent.mkdir(parents=True, exist_ok=True)
            SeqIO.write(seq_records, output_fasta_file, "fasta")
            SeqIO.write(seq_aa_records, output_fasta_file_aa, "fasta")


# %%
if msa_type == "anarci":
    save_as_fasta()

# %%
if msa_type == "anarci":

    def get_region_numbered_sequences(
        df_numbered_sequences_codons: pd.DataFrame,
        df_numbered_sequences_aa: pd.DataFrame,
        region: str,
        observed_columns: list,
    ):
        # Define the start and end column names for the relevant range
        region_observed_columns = get_region_observed_cols(region, observed_columns)
        start_col = region_observed_columns[0]
        end_col = region_observed_columns[-1]

        # Find the column indices for slicing
        start_idx = df_numbered_sequences_codons.columns.get_loc(start_col)
        end_idx = (
            df_numbered_sequences_codons.columns.get_loc(end_col) + 1
        )  # +1 because slicing is exclusive at the end

        # Concatenate all codons from start_col to end_col in each row into a single sequence
        region_numbered_sequences_codons = df_numbered_sequences_codons.apply(
            lambda row: "".join(row.iloc[start_idx:end_idx]), axis=1
        ).tolist()

        # Repeat for the amino acid sequences
        region_numbered_sequences_aa = df_numbered_sequences_aa.apply(
            lambda row: "".join(row.iloc[start_idx:end_idx]), axis=1
        ).tolist()

        return region_numbered_sequences_codons, region_numbered_sequences_aa


# %%
def get_region_sequences(
    alignment_or_df_sequences_codons,
    alignment_or_df_sequences_aa,
    region: str,
    msa_type: str,
    observed_columns: list,
):
    if msa_type == "anarci":
        region_sequences_codons, region_sequences_aa = get_region_numbered_sequences(
            alignment_or_df_sequences_codons,
            alignment_or_df_sequences_aa,
            region,
            observed_columns,
        )
    else:
        raise ValueError

    return region_sequences_codons, region_sequences_aa


# %% [markdown]
# ### Calculate codon distribution for each window


# %%
def calculate_windows_codon_distribution(
    alignment, window_size, min_windows_count=20, codon_size=3
):
    """Calculate the distribution of codons within each window across all sequences."""
    alignment_length = alignment.get_alignment_length()

    # Assert that the alignment length is a multiple of the codon size
    assert alignment_length % codon_size == 0, (
        "Alignment length must be a multiple of the codon size"
    )

    # Calculate the number of codons and sliding windows
    total_codons = alignment_length // codon_size
    total_windows = total_codons - window_size + 1
    if total_windows <= 0:
        total_windows = 1

    # Use the entire alignment if there are too few sliding windows
    if total_windows < min_windows_count:
        window_size = total_codons
        total_windows = 1

    # Dictionary to store codon distribution for each window
    distribution = {}

    for window_start in range(int(total_windows)):
        # Concatenate the slices of all sequences for this window
        concatenated_window = ""
        for record in alignment:
            # Extract the window in nucleotides and concatenate
            start_nuc = window_start * codon_size
            end_nuc = start_nuc + window_size * codon_size
            window_seq = str(record.seq[start_nuc:end_nuc])
            concatenated_window += window_seq

        # Break the concatenated window into codons and count occurrences
        codons = [
            concatenated_window[i : i + codon_size]
            for i in range(0, len(concatenated_window), codon_size)
            if len(concatenated_window[i : i + codon_size]) == codon_size
        ]

        # Process the codon distribution
        distribution[window_start] = utils.process_codons_counter(Counter(codons))

    return distribution


# %%
if msa_type == "anarci":

    def get_region_columns_indices(
        df_numbered_sequences_codons: pd.DataFrame,
        df_numbered_sequences_aa: pd.DataFrame,
        region: str,
        observed_columns: list,
    ):
        # Define the start and end column names for the relevant range
        region_observed_columns = get_region_observed_cols(region, observed_columns)
        start_col = region_observed_columns[0]
        end_col = region_observed_columns[-1]

        # Find the column indices for slicing
        start_idx = df_numbered_sequences_codons.columns.get_loc(start_col)
        end_idx = (
            df_numbered_sequences_codons.columns.get_loc(end_col) + 1
        )  # +1 because slicing is exclusive at the end
        return (start_col, end_col), (start_idx, end_idx)


# %%
if msa_type == "anarci":
    regions_start_indices = []
    regions_end_indices = []
    for region in regions[1:]:
        print(region)
        (start_col, end_col), (start_idx, end_idx) = get_region_columns_indices(
            df_numbered_sequences_in_frame_codons,
            df_numbered_sequences_in_frame_aa,
            region,
            observed_columns,
        )
        regions_start_indices.append(start_idx)
        regions_end_indices.append(end_idx - 1)

    print(regions_start_indices)
    print(regions_end_indices)

# %%
# %%time
window_size = 13  # Window size is 13 codons
codon_distribution_regions = []
alignment_regions = []
for region in regions:
    # Extract the relevant region sequences
    if region != "All":
        if msa_type == "anarci":
            (
                region_numbered_sequences_in_frame_codons,
                region_numbered_sequences_in_frame_aa,
            ) = get_region_sequences(
                df_numbered_sequences_in_frame_codons,
                df_numbered_sequences_in_frame_aa,
                region,
                msa_type,
                observed_columns,
            )
        else:
            raise ValueError
    else:
        region_numbered_sequences_in_frame_codons = numbered_sequences_in_frame_codons
        region_numbered_sequences_in_frame_aa = numbered_sequences_in_frame_aa

    # Save the sequences as FASTA file
    # Convert DataFrame to a list of SeqRecord objects
    seq_records = [
        SeqRecord(Seq(seq), id=str(index))
        for index, seq in enumerate(region_numbered_sequences_in_frame_codons)
    ]
    seq_aa_records = [
        SeqRecord(Seq(seq_aa), id=str(index))
        for index, seq_aa in enumerate(region_numbered_sequences_in_frame_aa)
    ]

    # Write to a FASTA file
    output_fasta_file = Path(product["aligned_sampled_sequences_regions"])
    if "fasta" not in str(output_fasta_file):
        # It is a directory
        output_fasta_file = (
            output_fasta_file / f"aligned_sampled_sequences_region={region}.fasta"
        )
    output_fasta_file.parent.mkdir(parents=True, exist_ok=True)
    output_fasta_file_aa = Path(product["aligned_sampled_sequences_aa_regions"])
    if "fasta" not in str(output_fasta_file_aa):
        # It is a directory
        output_fasta_file_aa = (
            output_fasta_file_aa / f"aligned_sampled_sequences_aa_region={region}.fasta"
        )
    output_fasta_file_aa.parent.mkdir(parents=True, exist_ok=True)
    SeqIO.write(seq_records, output_fasta_file, "fasta")
    SeqIO.write(seq_aa_records, output_fasta_file_aa, "fasta")

    # Load the aligned sequences from a FASTA file
    region_alignment = AlignIO.read(output_fasta_file, "fasta")
    print(
        f"Alignment length of '{region}' region: {region_alignment.get_alignment_length()} nucleotides"
    )

    # Calculate codon distribution
    codon_distribution = calculate_windows_codon_distribution(
        region_alignment, window_size
    )

    # codon_distribution is a dictionary where each key represents a window position,
    # and its value is a Counter object of codon counts in that window across all sequences
    alignment_regions.append(region_alignment)
    codon_distribution_regions.append(codon_distribution)

list(codon_distribution_regions[0].items())[:5]

# %%
len(codon_distribution_regions[0])

# %% [markdown]
# ### Visualize comparison of codon distributions across windows

# %%
# %%time
# Since the regions are in the order of size of the window, these plots are more relevant to the 'All' region
FIGURES_DIR = Path(product["figures"])
for region, codon_distribution in zip(regions, codon_distribution_regions):
    # Convert the codon_distribution dictionary to a DataFrame for easier plotting
    # Each row in the DataFrame will represent a window, each column a codon
    data = {
        window: {codon: count for codon, count in distribution.items()}
        for window, distribution in codon_distribution.items()
    }
    df_codon_distribution = pd.DataFrame.from_dict(data, orient="index").fillna(0)

    # Remove the "---" codon column
    if "---" in df_codon_distribution.columns:
        df_codon_distribution = df_codon_distribution.drop("---", axis=1)

    # Transpose the DataFrame to have codons on the y-axis and windows on the x-axis
    df_codon_distribution = df_codon_distribution.T
    display(df_codon_distribution)

    # Create the heatmap
    fig_codon_distributions_across_windows = plt.figure(figsize=(50, 20))
    sns.heatmap(df_codon_distribution, cmap="Blues", annot=False)
    plt.title(
        f"Codon count distribution across windows (excluding gaps) in the {region} region"
    )
    plt.xlabel("Window position")
    plt.ylabel("Codon")
    plt.show()

    # Save the figure
    fig_name = f"heatmap_of_codon_distributions_across_windows_region={region}"
    visualize.save_figure(fig_codon_distributions_across_windows, FIGURES_DIR, fig_name)

# %% [markdown]
# ### Close Dask cluster and connect to new one with different resources

# %%
# %%time
client.close()
cluster.close()

client, cluster = dask_config.init_cluster(profile="dinucleotide_randomization")
display(cluster)
display(client)

# %% [markdown]
# ### Randomize the sequences for dinucleotide-randomization model

# %%
num_repetitions = config.NUM_RANDOMIZATION_REPETITIONS
num_repetitions


# %%
# %%time
def randomize_dinucleotide(seq_list, seq_aa_list, iteration, base_seed=42):
    # Generate a unique seed for each sequence based on the iteration number and sequence index
    seeds = [(base_seed + iteration * len(seq_list) + i) for i in range(len(seq_list))]

    # Submit randomization tasks with unique seeds for reproducibility
    futures = [
        client.submit(utils.shuffle_dinucleotides, seq, seq_aa, seed=seed, pure=False)
        for (seq, seq_aa, seed) in zip(seq_list, seq_aa_list, seeds)
    ]
    results = client.gather(futures)

    # Extract randomized sequences and differences
    randomized_seqs, differences = zip(*results)

    total_differences = sum(differences)  # Sum of differences across all sequences
    return randomized_seqs, total_differences


# Repeat the randomization process
randomized_seqs = []
differences_list = []
for iteration in range(num_repetitions):
    start_time = time.time()
    rand_seqs, total_differences = randomize_dinucleotide(
        numbered_sequences_in_frame_codons, numbered_sequences_in_frame_aa, iteration
    )
    end_time = time.time()
    elapsed_time = (end_time - start_time) / 60.0  # Calculate elapsed time in minutes
    print(f"Finished iteration #{iteration} in {elapsed_time:.2f} minutes.")
    randomized_seqs.append(rand_seqs)
    differences_list.append(total_differences)


# %% [markdown]
# ### Compute ENC for each window in each randomization


# %%
def calculate_windows_enc(alignment, window_size, min_windows_count=20, codon_size=3):
    """Calculate the effective number of codons (ENC) within each window across all sequences."""
    alignment_length = alignment.get_alignment_length()

    # Assert that the alignment length is a multiple of the codon size
    assert alignment_length % codon_size == 0, (
        "Alignment length must be a multiple of the codon size"
    )

    # Calculate the number of codons and sliding windows
    total_codons = alignment_length // codon_size
    total_windows = total_codons - window_size + 1
    if total_windows <= 0:
        total_windows = 1

    # Use the entire alignment if there are too few sliding windows
    if total_windows < min_windows_count:
        window_size = total_codons
        total_windows = 1

    # Dictionary to store codon ENC values for each window
    enc_values = {}

    # Dictionary to store total codon count without gaps for each window
    number_of_codon_counts_without_gaps = {}

    # Dictionary to store amino acid diversity for each window
    number_of_unique_amino_acids = {}

    enc = cb.scores.EffectiveNumberOfCodons()
    for window_start in range(int(total_windows)):
        # Concatenate the slices of all sequences for this window
        concatenated_window = ""
        for record in alignment:
            # Extract the window in nucleotides and concatenate
            start_nuc = window_start * codon_size
            end_nuc = start_nuc + window_size * codon_size
            window_seq = str(record.seq[start_nuc:end_nuc])
            concatenated_window += window_seq

        # Preprocess to remove gaps ('---' codons) and 'N'
        concatenated_window = utils.preprocess_sequences([concatenated_window])[0]

        # Calculate the ENC of the concatenated window
        enc_values[window_start] = enc.get_score(concatenated_window)

        # Count the codons in the concatenated window
        codons = [
            concatenated_window[i : i + codon_size]
            for i in range(0, len(concatenated_window), codon_size)
            if len(concatenated_window[i : i + codon_size]) == codon_size
        ]
        codon_counts = Counter(codons)

        # Calculate total codon count (without gaps)
        number_of_codon_counts_without_gaps[window_start] = sum(codon_counts.values())

        # Calculate the number of amino acids in the concatenated window (to validate that it make sense to use ENC)
        # Map codons to amino acids and count unique amino acids
        amino_acids = set()
        for codon in codon_counts:
            if codon in CODON_2_AA:
                amino_acids.add(CODON_2_AA[codon])

        number_of_unique_amino_acids[window_start] = len(amino_acids)

    return enc_values, number_of_codon_counts_without_gaps, number_of_unique_amino_acids


# %%
def process_randomized_idx(
    idx,
    rand_seqs,
    regions,
    msa_type,
    observed_columns,
    df_numbered_sequences_in_frame_aa,
    numbered_sequences_in_frame_aa,
    product,
    output_prefix,
    analysis_fn,
    **analysis_kwargs,
):
    analysis_regions = []
    alignment_regions = []
    region_logs = []

    df_randomized_numbered_sequences_codons = None
    for region in regions:
        # Extract the relevant region sequences
        if region != "All":
            if msa_type == "anarci":
                # Convert to codons
                if df_randomized_numbered_sequences_codons is None:
                    df_randomized_numbered_sequences_codons = df_aa2codon(
                        rand_seqs, df_numbered_sequences_in_frame_aa
                    )

                (
                    region_randomized_numbered_sequences_codons,
                    region_randomized_numbered_sequences_aa,
                ) = get_region_sequences(
                    df_randomized_numbered_sequences_codons,
                    df_numbered_sequences_in_frame_aa,
                    region,
                    msa_type,
                    observed_columns,
                )
            else:
                raise ValueError
        else:
            region_randomized_numbered_sequences_codons = rand_seqs
            region_randomized_numbered_sequences_aa = numbered_sequences_in_frame_aa

        # Save the sequences as FASTA file
        # Convert DataFrame to a list of SeqRecord objects
        seq_records = [
            SeqRecord(Seq(seq), id=str(index))
            for index, seq in enumerate(region_randomized_numbered_sequences_codons)
        ]
        seq_aa_records = [
            SeqRecord(Seq(seq_aa), id=str(index))
            for index, seq_aa in enumerate(region_randomized_numbered_sequences_aa)
        ]

        # Write to a FASTA file
        output_fasta_file = Path(product["aligned_sampled_sequences_regions"])
        if "fasta" not in str(output_fasta_file):
            # It is a directory
            output_fasta_file = (
                output_fasta_file / f"{output_prefix}_idx={idx}_region={region}.fasta"
            )
        output_fasta_file.parent.mkdir(parents=True, exist_ok=True)
        output_fasta_file_aa = Path(product["aligned_sampled_sequences_aa_regions"])
        if "fasta" not in str(output_fasta_file_aa):
            # It is a directory
            output_fasta_file_aa = (
                output_fasta_file_aa
                / f"{output_prefix}_aa_idx={idx}_region={region}.fasta"
            )
        output_fasta_file_aa.parent.mkdir(parents=True, exist_ok=True)
        SeqIO.write(seq_records, output_fasta_file, "fasta")
        SeqIO.write(seq_aa_records, output_fasta_file_aa, "fasta")

        # Load the aligned sequences from a FASTA file
        region_randomized_alignment = AlignIO.read(output_fasta_file, "fasta")
        region_logs.append(
            f"Alignment length of '{region}' region: {region_randomized_alignment.get_alignment_length()} nucleotides"
        )

        analysis_result = analysis_fn(region_randomized_alignment, **analysis_kwargs)

        alignment_regions.append(region_randomized_alignment)
        analysis_regions.append(analysis_result)

    return (
        idx,
        region_logs,
        alignment_regions,
        analysis_regions,
    )


# %%
def analyze_enc(region_randomized_alignment, window_size):
    enc_values, number_of_codon_counts_without_gaps, number_of_unique_amino_acids = (
        calculate_windows_enc(region_randomized_alignment, window_size)
    )
    return {
        "enc_values": enc_values,
        "number_of_codon_counts_without_gaps": number_of_codon_counts_without_gaps,
        "number_of_unique_amino_acids": number_of_unique_amino_acids,
    }


# %%
# %%time
randomized_enc_regions = [None] * len(randomized_seqs)
randomized_alignment_regions = [None] * len(randomized_seqs)

randomized_number_of_codon_counts_without_gaps_regions = [None] * len(randomized_seqs)
randomized_number_of_unique_amino_acids_regions = [None] * len(randomized_seqs)

futures = []
for idx, rand_seqs in enumerate(randomized_seqs):
    futures.append(
        client.submit(
            process_randomized_idx,
            idx,
            rand_seqs,
            regions,
            msa_type,
            observed_columns,
            df_numbered_sequences_in_frame_aa,
            numbered_sequences_in_frame_aa,
            product,
            "aligned_sampled_dinucleotide_randomized_sequences",
            analyze_enc,
            window_size=window_size,
            pure=False,
        )
    )

for future in futures:
    (
        idx,
        region_logs,
        randomized_region_alignments,
        randomized_region_analysis,
    ) = future.result()

    print(f"index {idx}:")
    for line in region_logs:
        print(line)

    randomized_alignment_regions[idx] = randomized_region_alignments
    randomized_enc_regions[idx] = [x["enc_values"] for x in randomized_region_analysis]
    randomized_number_of_codon_counts_without_gaps_regions[idx] = [
        x["number_of_codon_counts_without_gaps"] for x in randomized_region_analysis
    ]
    randomized_number_of_unique_amino_acids_regions[idx] = [
        x["number_of_unique_amino_acids"] for x in randomized_region_analysis
    ]

list(randomized_enc_regions[0][0].items())[:5]

# %%
randomized_enc_regions[0][0]

# %%
randomized_number_of_codon_counts_without_gaps_regions[0][0]

# %%
randomized_number_of_unique_amino_acids_regions[0][0]

# %%
# Transformation logic
num_regions = len(randomized_enc_regions[0])  # Number of regions (sublists length)
windows_per_region = [
    list(randomized_enc_regions[0][region].keys()) for region in range(num_regions)
]

# Initialize the transformed structure
transformed = [
    {window: [] for window in windows_per_region[region]}
    for region in range(num_regions)
]

# Populate the transformed structure
for repeat in randomized_enc_regions:  # Iterate over all repeats
    for region_idx, region_enc_values in enumerate(repeat):  # Iterate over all regions
        for window, enc_val in region_enc_values.items():  # Iterate over enc_values
            transformed[region_idx][window].append(enc_val)


# %%
# %%time
# Since the regions are in the order of size of the window, these plots are more relevant to the 'All' region
for region_idx, alignment in enumerate(alignment_regions):
    region = regions[region_idx]
    # For real sequences
    enc_values, number_of_codon_counts_without_gaps, number_of_unique_amino_acids = (
        calculate_windows_enc(alignment, window_size)
    )

    if msa_type == "anarci":
        for repeat_idx, _ in enumerate(
            randomized_number_of_codon_counts_without_gaps_regions
        ):  # Iterate over all repeats
            assert (
                randomized_number_of_codon_counts_without_gaps_regions[repeat_idx][
                    region_idx
                ]
                == number_of_codon_counts_without_gaps
            )

    for repeat_idx, _ in enumerate(
        randomized_number_of_unique_amino_acids_regions
    ):  # Iterate over all repeats
        assert (
            randomized_number_of_unique_amino_acids_regions[repeat_idx][region_idx]
            == number_of_unique_amino_acids
        )

    # enc_values is a dictionary where each key represents a window position,
    # and its value is ENC value in that window across all sequences
    display(list(enc_values.items())[:5])
    display(list(number_of_codon_counts_without_gaps.items())[:5])
    display(list(number_of_unique_amino_acids.items())[:5])
    print(
        f"Minimum ENC: {min([v for k, v in enc_values.items()])}\nMaximum ENC: {max([v for k, v in enc_values.items()])}"
    )

    # Convert to DataFrame for plotting
    enc_df = pd.DataFrame(list(enc_values.items()), columns=["Window", "ENC"])
    aa_df = pd.DataFrame(
        list(number_of_unique_amino_acids.items()), columns=["Window", "Amino Acids"]
    )
    codon_df = pd.DataFrame(
        list(number_of_codon_counts_without_gaps.items()),
        columns=["Window", "Codon Count"],
    )

    # For randomized sequences
    # Compute the mean, min and max (for a shaded area covering all points)
    enc_dict = transformed[region_idx]
    x = list(enc_dict.keys())  # Windows on the x-axis
    y_values = np.array([enc_dict[window] for window in x])  # All repeats as a matrix
    mean = y_values.mean(axis=1)  # Mean across repeats
    min_values = y_values.min(axis=1)  # Minimum value for each window
    max_values = y_values.max(axis=1)  # Maximum value for each window

    # Create a figure and a set of twin axes
    fig_width = visualize.FIG_FULL_WIDTH - visualize.MATPLOTLIB_PAD_INCHES
    fig_height = visualize.FIG_MAX_HEIGHT / 3 - visualize.MATPLOTLIB_PAD_INCHES
    fig, ax1 = plt.subplots(figsize=(fig_width, fig_height))

    # Plot real ENC values
    palette = visualize.colorbrewer_set2_3
    (line1,) = ax1.plot(
        enc_df["Window"],
        enc_df["ENC"],
        linewidth=0.7,
        marker="o",
        markersize=1,
        color=palette[0],
        label="Observed ENC",
    )
    ax1.set_xlabel("Window position")
    ax1.set_ylabel("ENC value")
    ax1.tick_params(axis="y")

    # Plot randomized ENC values
    (line_rand,) = ax1.plot(
        x,
        mean,
        linewidth=0.7,
        marker="^",
        markersize=1,
        color=palette[1],
        label="Randomized ENC (mean and full range)",
    )
    ax1.fill_between(x, min_values, max_values, color=palette[1], alpha=0.3)

    if msa_type == "anarci" and region == "All":
        # Add alternating colored regions
        for idx, (start, end) in enumerate(
            zip(regions_start_indices, regions_end_indices)
        ):
            if idx % 2 == 0:  # Alternate shading
                ax1.axvspan(
                    start, end, facecolor=palette[2], alpha=0.15, edgecolor="none"
                )

        # Add labels for regions
        for idx, (start, end) in enumerate(
            zip(regions_start_indices, regions_end_indices)
        ):
            mid = (start + end) / 2
            ax1.text(
                mid,
                ax1.get_ylim()[1] * 1.005,
                regions[idx + 1],
                ha="center",
                va="bottom",
            )

    # Create a second y-axis for codon counts
    ax2 = ax1.twinx()
    (line2,) = ax2.plot(
        codon_df["Window"],
        codon_df["Codon Count"],
        linestyle=":",
        linewidth=0.7,
        marker="s",
        markersize=1,
        color=palette[2],
        label="Codon count",
    )
    ax2.set_ylabel("Codon count (without gaps)")
    ax2.tick_params(axis="y")

    # Combine legends
    lines = [line1, line_rand, line2]
    labels = [line.get_label() for line in lines]
    ax1.legend(
        lines,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.21),
        ncol=3,
        frameon=False,
    )
    ax1.grid(visible=False)  # Disable grid for the first axis
    ax2.grid(visible=False)  # Disable grid for the second axis

    # Set spine colors for ax1
    ax1.spines["top"].set_color("black")
    ax1.spines["bottom"].set_color("black")
    ax1.spines["left"].set_color("black")
    ax1.spines["right"].set_color("black")

    # Set spine colors for ax2
    ax2.spines["top"].set_color("black")
    ax2.spines["bottom"].set_color("black")
    ax2.spines["left"].set_color("black")
    ax2.spines["right"].set_color("black")

    # Ensure ticks and labels are visible
    ax1.tick_params(axis="x", which="both")
    ax1.xaxis.set_tick_params(which="both", bottom=True)

    if msa_type == "anarci" and region == "All":
        # Set x-axis limits to one unit below the minimum and one unit above the maximum
        x_min, x_max = min(x), max(max(x), max(regions_end_indices))
        ax1.set_xlim(x_min - 1, x_max + 1)

        # Use ticker to set ticks every 15 units
        ax1.xaxis.set_major_locator(MultipleLocator(15))

    scale_left_right = 0.085  # Larger --> wider
    scale_top_bottom = 0  # Larger --> shorter
    plt.subplots_adjust(
        left=(1 - scale_left_right) * fig.subplotpars.left,
        right=(1 + scale_left_right) * fig.subplotpars.right,
        top=(1 - scale_top_bottom) * fig.subplotpars.top,
        bottom=(1 + scale_top_bottom) * fig.subplotpars.bottom,
    )

    plt.show()

    # Save the figure
    fig_name = f"ENC_values_aa_diversity_codon_count_across_windows_region={region}"
    visualize.save_figure(fig, FIGURES_DIR, fig_name)


# %% [markdown]
# ### Calculate effective number of codons (ENC) for the entire sequences

# %%
# %%time
for region, alignment in zip(regions, alignment_regions):
    seqs = [str(record.seq) for record in alignment]
    # Preprocess sequences to remove gaps and 'N'
    seqs = utils.preprocess_sequences(seqs)
    enc = cb.scores.EffectiveNumberOfCodons()
    seq_scores = enc.get_score(seqs)

    fig_enc_values = plt.figure()
    sns.histplot(seq_scores, bins=50)
    plt.xlabel("ENC value")
    plt.ylabel("Number of sequences")
    plt.title(f"ENC values for the {region} region")
    plt.show()

    # Save the figure
    fig_name = f"histogram_of_ENC_values_region={region}"
    visualize.save_figure(fig_enc_values, FIGURES_DIR, fig_name)


# %% [markdown]
# ### Compute codon counts for each region


# %%
regions_codon_counts = []
regions_sequences = []
regions_sequences_aa = []
for region, alignment in zip(regions, alignment_regions):
    seqs = [str(record.seq) for record in alignment]
    regions_sequences.append(seqs)

    # Get the amino acid sequence
    seqs_aa = [dna_tables.nt_seq2aa_seq(seq) for seq in seqs]
    regions_sequences_aa.append(seqs_aa)

    # Remove the '---' codon (gap)
    seqs = utils.preprocess_sequences(seqs)

    # Concatenate all DNA sequences into one long string
    seqs = "".join(seqs)

    # Get codon counts
    codon_counter = Counter(dna_tables.nt_seq2codon_seq_list(seqs))
    codon_counter = utils.process_codons_counter(codon_counter)
    regions_codon_counts.append(codon_counter)

regions_codon_counts[0]

# %%
regions_sequences[0][0]

# %%
regions_sequences_aa[0][0]

# %%
len(regions_codon_counts[0])

# %% [markdown]
# ### Compute codon frequencies for each region

# %%
pd.set_option("display.max_rows", None)
pd.set_option("display.precision", 20)

# %%
df_regions_codon_counts = [
    utils.convert_codons_counter_to_detailed_dataframe(c) for c in regions_codon_counts
]
df_regions_codon_counts[0]

# %%
df_regions_codon_counts = [
    utils.process_codons_detailed_dataframe(df) for df in df_regions_codon_counts
]
df_regions_codon_counts[0]

# %%
for df in df_regions_codon_counts:
    df["aa"] = df["aa"].replace(dna_tables.AA_2_NAME)

# %%
for region, df in zip(regions, df_regions_codon_counts):
    total_number_of_codons = df["count"].sum()
    print(f"Region {region} - total number of codons: {total_number_of_codons:,}")

# %%
df_regions_codon_counts[0]["frequency"].sum()

# %%
df_regions_codon_counts[0].groupby("aa")["frequency_in_aa"].transform(lambda x: x.sum())

# %% [markdown]
# ### Convert the DataFrames to show also details about amino acids

# %%
df_regions_aa_counts = [
    utils.convert_processed_codons_detailed_dataframe_to_amino_acids_detailed_dataframe(
        df
    )
    for df in df_regions_codon_counts
]

if to_display:
    display(df_regions_aa_counts[:5])

# %%
assert all(
    df.index.equals(df_regions_aa_counts[0].index) for df in df_regions_aa_counts
)
assert all(
    df["aa"].equals(df_regions_aa_counts[0]["aa"]) for df in df_regions_aa_counts
)
assert all(
    df["codon"].equals(df_regions_aa_counts[0]["codon"]) for df in df_regions_aa_counts
)

# %% [markdown]
# ### Cluster codon frequencies of all sources


# %%
distance_types = utils.DISTANCE_TYPES
distance_labels = [
    f"{visualize.get_formatted_distance_type(dt)} {visualize.get_distance_or_correlation(dt)}"
    for dt in distance_types
]
criteria_list = ["frequency", "frequency_in_aa", "frequency_in_aa_normalized_by_max"]

# %%
df_regions_codon_counts[0]["count"]

# %% [markdown]
# #### criteria_name = "region"

# %%
# %%time
# Hierarchically-clustering
fig_dir = FIGURES_DIR / "codon_frequencies_hierarchically_clustering"
criteria_name = "region"

for criteria in criteria_list:
    visualize.plot_hierarchically_clustering(
        data_sources_dfs=df_regions_codon_counts,
        variable=criteria,
        sources_labels=regions,
        source_type="codon",
        figure_size=(7, 10),
        dendrogram_ratio=(
            0.000001,
            0.000001,
        ),  # Effectively removes it but keeps the order
        dir_path=fig_dir,
    )

# %%
# %%time
# Hierarchically-clustering
fig_dir = FIGURES_DIR / "codon_frequencies_heatmap_ordered"

for criteria in criteria_list:
    visualize.plot_heatmap_ordered(
        data_sources_dfs=df_regions_codon_counts,
        variable=criteria,
        sources_labels=regions,
        source_type="codon",
        criteria=criteria_name,
        dir_path=fig_dir,
    )

# %% [markdown]
# ### Cluster codon frequencies of all regions, using distances


# %% [markdown]
# ### Compute empirical p-values


# %% [markdown]
# ### Use column-shuffling randomization


# %%
def randomize_column_shuffling(
    sequences,
    amino_acid_sequences,
    swap_multiplier=10.0,
    count_differences=True,
    testing=True,
    seed=42,
):
    rng = random.Random(seed)

    num_sequences = len(sequences)
    codon_length = len(sequences[0]) // 3

    # Convert sequences to lists of codon lists for easier manipulation
    sequences = [dna_tables.nt_seq2codon_seq_list(seq) for seq in sequences]

    # Ensure no mixed codons (codons with both gaps and nucleotides)
    for seq in sequences:
        for codon in seq:
            assert codon == "---" or "-" not in codon, f"Invalid codon found: {codon}"

    swap_count = 0
    total_codons = num_sequences * codon_length
    target_swaps = int(total_codons * swap_multiplier)

    original_sequences = ["".join(seq) for seq in sequences]

    allowed_nucleotides = set("ACGTacgt")
    while swap_count < target_swaps:
        col1, col2 = rng.sample(range(codon_length), 2)
        for row in range(num_sequences):
            codon1 = sequences[row][col1]
            if not all(nucleotide in allowed_nucleotides for nucleotide in codon1):
                continue
            codon2 = sequences[row][col2]
            if not all(nucleotide in allowed_nucleotides for nucleotide in codon2):
                continue
            if codon1 != codon2 and dna_tables.CODON_2_AA.get(
                codon1
            ) == dna_tables.CODON_2_AA.get(codon2):
                # Ensure codons do not include gaps
                assert "-" not in codon1 and "-" not in codon2, (
                    f"Invalid codons found: {codon1}, {codon2}"
                )
                sequences[row][col1], sequences[row][col2] = codon2, codon1
                swap_count += 1

    # Convert sequences back to strings
    sequences = ["".join(seq) for seq in sequences]

    # Count differences if required
    final_differences = np.zeros(num_sequences, dtype=int)
    if count_differences:
        for row in range(num_sequences):
            final_differences[row] = sum(
                1
                for codon_orig, codon_rand in zip(
                    dna_tables.nt_seq2codon_seq_list(original_sequences[row]),
                    dna_tables.nt_seq2codon_seq_list(sequences[row]),
                )
                if codon_orig != codon_rand
            )
        total_differences = np.sum(final_differences)
        print(f"Total different codons: {total_differences:,}")

    # Testing preservation of amino acid sequence
    if testing:
        for seq, aa_seq in zip(sequences, amino_acid_sequences):
            translated_seq = dna_tables.nt_seq2aa_seq(seq)
            assert translated_seq == aa_seq, "Amino acid sequence altered."

    return sequences


def repeat_randomize_column_shuffling(
    sequences: list[str], sequences_aa: list[str], num_repetitions: int, client: Client
) -> list[list[str]]:
    """Repeat the randomize_column_shuffling function for a given number of repetitions on a list of sequences.

    Args:
        sequences: A list of input sequences to be randomized.
        sequences_aa: A list of corresponding amino acid sequences.
        num_repetitions: The number of times to repeat the randomization.
        client: The Dask client to use for parallel computation.

    Returns:
        A list containing lists of randomized sequences, repeated num_repetitions times.
    """
    futures: list[Future] = []
    for i in range(num_repetitions):
        future = client.submit(
            randomize_column_shuffling, sequences, sequences_aa, seed=i, pure=False
        )
        futures.append(future)

    wait(futures)
    randomized_sequences = [future.result() for future in futures]

    return randomized_sequences


# %%
num_repetitions = config.NUM_RANDOMIZATION_REPETITIONS
num_repetitions

# %%
# %%time
randomized_sequences = repeat_randomize_column_shuffling(
    numbered_sequences_in_frame_codons,
    numbered_sequences_in_frame_aa,
    num_repetitions=num_repetitions,
    client=client,
)
randomized_sequences[0][:5]


# %% [markdown]
# ### Compute codon distribution for each region in each randomization


# %%
def analyze_codon_distribution(region_randomized_alignment, window_size):
    codon_distribution = calculate_windows_codon_distribution(
        region_randomized_alignment, window_size
    )
    return {
        "codon_distribution": codon_distribution,
    }


# %%
# %%time
randomized_codon_distribution_regions = [None] * len(randomized_sequences)
randomized_alignment_regions = [None] * len(randomized_sequences)
futures = []
for idx, rand_seqs in enumerate(randomized_sequences):
    futures.append(
        client.submit(
            process_randomized_idx,
            idx,
            rand_seqs,
            regions,
            msa_type,
            observed_columns,
            df_numbered_sequences_in_frame_aa,
            numbered_sequences_in_frame_aa,
            product,
            "aligned_sampled_column_shuffling_randomized_sequences",
            analyze_codon_distribution,
            window_size=window_size,
            pure=False,
        )
    )

for future in futures:
    (
        idx,
        region_logs,
        randomized_region_alignments,
        randomized_region_analysis,
    ) = future.result()

    print(f"index {idx}:")
    for line in region_logs:
        print(line)

    randomized_alignment_regions[idx] = randomized_region_alignments
    randomized_codon_distribution_regions[idx] = [
        x["codon_distribution"] for x in randomized_region_analysis
    ]

list(randomized_codon_distribution_regions[0][0].items())[:5]


# %% [markdown]
# ### Compute codon counts for each region


# %%
len(randomized_alignment_regions)

# %%
# %%time
regions_randomized_codon_counts = [[] for _ in randomized_sequences]
regions_randomized_sequences = [[] for _ in randomized_sequences]
regions_randomized_sequences_aa = [[] for _ in randomized_sequences]

for idx, alignment_list in enumerate(randomized_alignment_regions):
    for region, alignment in zip(regions, alignment_list):
        seqs = [str(record.seq) for record in alignment]
        regions_randomized_sequences[idx].append(seqs)

        # Get the amino acid sequence
        seqs_aa = [dna_tables.nt_seq2aa_seq(seq) for seq in seqs]
        regions_randomized_sequences_aa[idx].append(seqs_aa)

        # Preprocess to remove gaps ('---' codons) and 'N'
        seqs = utils.preprocess_sequences(seqs)

        # Concatenate all DNA sequences into one long string
        seqs = "".join(seqs)

        # Get codon counts
        codon_counter = Counter(dna_tables.nt_seq2codon_seq_list(seqs))
        codon_counter = utils.process_codons_counter(codon_counter)
        regions_randomized_codon_counts[idx].append(codon_counter)

regions_randomized_codon_counts[0][0]

# %%
regions_randomized_sequences[0][0][:5]

# %%
regions_randomized_sequences_aa[0][0][:5]

# %%
len(regions_randomized_codon_counts[0])

# %% [markdown]
# ### Compute codon frequencies for each region

# %%
pd.set_option("display.max_rows", None)
pd.set_option("display.precision", 20)

# %%
# Convert the nested list of codon counts into dataframes
df_regions_randomized_codon_counts = [
    [utils.convert_codons_counter_to_detailed_dataframe(c) for c in codon_count_list]
    for codon_count_list in regions_randomized_codon_counts
]

# Access the first dataframe for the first region of the first randomized sequence
df_regions_randomized_codon_counts[0][0]

# %%
# Process the nested list of dataframes
df_regions_randomized_codon_counts = [
    [utils.process_codons_detailed_dataframe(df) for df in df_list]
    for df_list in df_regions_randomized_codon_counts
]

# Access the first processed dataframe for the first region of the first randomized sequence
df_regions_randomized_codon_counts[0][0]

# %%
# Replace amino acid abbreviations with full names in all dataframes
for df_list in df_regions_randomized_codon_counts:
    for df in df_list:
        df["aa"] = df["aa"].replace(dna_tables.AA_2_NAME)


# %%
# Calculate and print the total number of codons for each region across all randomized sequences
for region, df_list in zip(regions, df_regions_randomized_codon_counts[0]):
    total_number_of_codons = df_list["count"].sum()
    print(f"Region {region} - total number of codons: {total_number_of_codons:,}")


# %%
# Sum frequencies for the first region of the first randomized sequence
df_regions_randomized_codon_counts[0][0]["frequency"].sum()

# %%
df_regions_randomized_codon_counts[0][0].groupby("aa")["frequency_in_aa"].transform(
    lambda x: x.sum()
)

# %% [markdown]
# ### Convert the DataFrames to show also details about amino acids

# %%
# Convert processed codon dataframes to amino acid dataframes for each randomized sequence and region
df_randomized_regions_aa_counts = [
    [
        utils.convert_processed_codons_detailed_dataframe_to_amino_acids_detailed_dataframe(
            df
        )
        for df in df_list
    ]
    for df_list in df_regions_randomized_codon_counts
]

if to_display:
    # Display the first five converted dataframes from the first randomized sequence
    display(df_randomized_regions_aa_counts[0][:5])


# %%
# Assertions to check that all dataframes are consistent in terms of indices, amino acid names, and codons
assert all(
    all(df.index.equals(df_list[0].index) for df in df_list)
    for df_list in df_randomized_regions_aa_counts
)
assert all(
    all(df["aa"].equals(df_list[0]["aa"]) for df in df_list)
    for df_list in df_randomized_regions_aa_counts
)
assert all(
    all(df["codon"].equals(df_list[0]["codon"]) for df in df_list)
    for df_list in df_randomized_regions_aa_counts
)


# %% [markdown]
# ### Compare observed and randomized region distances


# %%
def compute_empirical_p_value(
    pair_idx: int,
    df_regions_pair: pd.Series,
    dfs_observed: list,
    dfs_randomized: list,
    criteria: str,
    distance_type: str,
) -> float:
    print(f"criteria: {criteria}, distance_type: {distance_type}")
    observed_pairs_distances = []
    randomized_pairs_distances = []
    p_values = []
    region1_idx = df_regions_pair["regions_pair_idx"][0]
    region2_idx = df_regions_pair["regions_pair_idx"][1]

    # Calculate distances
    # Observed
    observed_pair_distance = utils.compute_distance(
        x=dfs_observed[region1_idx],
        y=dfs_observed[region2_idx],
        criteria=criteria,
        distance_type=distance_type,
    )

    observed_pairs_distances.append(observed_pair_distance)

    # Randomized
    assert len(dfs_randomized) == num_repetitions
    dfs_randomized_region1_idx = [
        nested_list[region1_idx] for nested_list in dfs_randomized
    ]
    dfs_randomized_region2_idx = [
        nested_list[region2_idx] for nested_list in dfs_randomized
    ]
    randomized_pair_distance = [
        utils.compute_distance(
            x=df1, y=df2, criteria=criteria, distance_type=distance_type
        )
        for df1, df2 in zip(dfs_randomized_region1_idx, dfs_randomized_region2_idx)
    ]

    print(f"observed_pair_distance: {observed_pair_distance}")

    randomized_pairs_distances.append(randomized_pair_distance)

    # Calculate the empirical p-value
    if distance_type in ["euclidean", "manhattan", "kl", "jsd"]:
        p_value = (
            np.sum(np.array(randomized_pair_distance) >= observed_pair_distance)
            / num_repetitions
        )
    elif distance_type in ["pearson", "spearman"]:
        p_value = (
            np.sum(np.array(randomized_pair_distance) <= observed_pair_distance)
            / num_repetitions
        )
    else:
        raise ValueError

    p_values.append(p_value)

    if to_display:
        print(f"Observed {distance_type} distance: {observed_pair_distance}")
        [
            print(
                f"Randomized {distance_type} distance of index #{idx}: {randomized_pair_distance[idx]}"
            )
            for idx in range(len(randomized_pair_distance))
        ]
        print(f"P-value: {p_value}")

    return p_value


# %%
# Generate all unique pairs of regions
df_regions_pairs = utils.generate_source_combinations_dataframe(
    regions, column_name="regions"
)
df_regions_pairs[:10]

# %%
assert numbered_sequences_in_frame_codons == regions_sequences[0]
assert numbered_sequences_in_frame_aa == regions_sequences_aa[0]


# %%
# %%time
empirical_p_values_codon_frequencies = []
for pair_idx, row in df_regions_pairs.iterrows():
    print(row)
    # Nested dictionary to store empirical p-values
    empirical_p_values = {
        criteria: {
            distance_type: compute_empirical_p_value(
                pair_idx,
                row,
                df_regions_codon_counts,
                df_regions_randomized_codon_counts,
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
display(empirical_p_values_codon_frequencies[:5])

# %%
regions_pair_idx = visualize.get_regions_pair_index(df_regions_pairs, "CDR1", "All")
regions_pair_idx

# %%
empirical_p_values_codon_frequencies[regions_pair_idx]

# %% [markdown]
# ### Close Dask cluster

# %%
# %%time
client.close()
cluster.close()

# %%
# %%time
# Hierarchically-clustering
fig_dir = FIGURES_DIR / "codon_frequencies_distance_or_correlation_clustering"

for criteria in criteria_list:
    visualize.plot_hierarchically_clustering_using_distances(
        data_sources_dfs=df_regions_codon_counts,
        variable=criteria,
        criteria=criteria_name,
        sources_labels=regions,
        source_type="codon",
        distance_types=distance_types,
        distance_labels=distance_labels,
        dendrogram_ratio=(
            0.000001,
            0.000001,
        ),  # Effectively removes it but keeps the order
        dir_path=fig_dir,
    )

# %%
# %%time
# Hierarchically-clustering
fig_dir = FIGURES_DIR / "codon_frequencies_distance_or_correlation_heatmap"

for criteria in criteria_list:
    visualize.plot_heatmap_using_distances(
        data_sources_dfs=df_regions_codon_counts,
        variable=criteria,
        criteria=criteria_name,
        sources_labels=regions,
        source_type="codon",
        distance_types=distance_types,
        distance_labels=distance_labels,
        figure_size=(7, 7),
        dir_path=fig_dir,
    )

# %%
# %%time
# Hierarchically-clustering
fig_dir = FIGURES_DIR / "codon_frequencies_distance_or_correlation_heatmap_with_pvalues"

for criteria in criteria_list:
    for format_pvalue in [False, True]:
        visualize.plot_heatmap_using_distances_and_pvalues(
            data_sources_dfs=df_regions_codon_counts,
            variable=criteria,
            criteria=criteria_name,
            sources_labels=regions,
            source_type="codon",
            distance_types=distance_types,
            distance_labels=distance_labels,
            empirical_p_values_codon_frequencies=empirical_p_values_codon_frequencies,
            num_repetitions=num_repetitions,
            df_regions_pairs=df_regions_pairs,
            format_pvalue=format_pvalue,
            dir_path=fig_dir,
        )

# %% [markdown]
# ### Cluster amino acid frequencies of all regions


# %%
# %%time
# Hierarchically-clustering
fig_dir = FIGURES_DIR / "aa_frequencies_clustering"

for criteria in ["frequency"]:
    visualize.plot_hierarchically_clustering(
        data_sources_dfs=df_regions_aa_counts,
        variable=criteria,
        sources_labels=regions,
        source_type="aa",
        figure_size=(7, 10),
        dendrogram_ratio=(
            0.000001,
            0.000001,
        ),  # Effectively removes it but keeps the order
        dir_path=fig_dir,
    )

# %%
# %%time
# Hierarchically-clustering
fig_dir = FIGURES_DIR / "aa_frequencies_heatmap_ordered"

for criteria in ["frequency"]:
    visualize.plot_heatmap_ordered(
        data_sources_dfs=df_regions_aa_counts,
        variable=criteria,
        sources_labels=regions,
        source_type="aa",
        criteria=criteria_name,
        dir_path=fig_dir,
    )

# %% [markdown]
# ### Cluster amino acid frequencies of all regions, using distances


# %%
# %%time
# Hierarchically-clustering
fig_dir = FIGURES_DIR / "aa_frequencies_distance_or_correlation_clustering"

for criteria in ["frequency"]:
    visualize.plot_hierarchically_clustering_using_distances(
        data_sources_dfs=df_regions_aa_counts,
        variable=criteria,
        criteria=criteria_name,
        sources_labels=regions,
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
# #### criteria_name = "window position"


# %%
def calculate_frequencies_for_each_window(
    alignment, window_size, min_windows_count=20, codon_size=3
):
    """Calculate the frequencies within each window across all sequences."""
    alignment_length = alignment.get_alignment_length()

    # Assert that the alignment length is a multiple of the codon size
    assert alignment_length % codon_size == 0, (
        "Alignment length must be a multiple of the codon size"
    )

    # Calculate the number of codons and sliding windows
    total_codons = alignment_length // codon_size
    total_windows = total_codons - window_size + 1
    if total_windows <= 0:
        total_windows = 1

    # Use the entire alignment if there are too few sliding windows
    if total_windows < min_windows_count:
        window_size = total_codons
        total_windows = 1

    # List to store frequencies for each window
    df_windows_codon_counts = []
    df_windows_aa_counts = []

    for window_start in range(int(total_windows)):
        # Concatenate the slices of all sequences for this window
        concatenated_window = ""
        for record in alignment:
            # Extract the window in nucleotides and concatenate
            start_nuc = window_start * codon_size
            end_nuc = start_nuc + window_size * codon_size
            window_seq = str(record.seq[start_nuc:end_nuc])
            concatenated_window += window_seq

        # Preprocess to remove gaps ('---' codons) and 'N'
        concatenated_window = utils.preprocess_sequences([concatenated_window])[0]

        # Calculate the frequencies of the concatenated window
        codon_counter = Counter(dna_tables.nt_seq2codon_seq_list(concatenated_window))
        codon_counter = utils.process_codons_counter(codon_counter)

        df_codon_counter = utils.convert_codons_counter_to_detailed_dataframe(
            codon_counter
        )
        df_codon_counter = utils.process_codons_detailed_dataframe(df_codon_counter)
        df_codon_counter["aa"] = df_codon_counter["aa"].replace(dna_tables.AA_2_NAME)
        df_windows_codon_counts.append(df_codon_counter)

        df_aa_counter = utils.convert_processed_codons_detailed_dataframe_to_amino_acids_detailed_dataframe(
            df_codon_counter
        )
        df_windows_aa_counts.append(df_aa_counter)

    return df_windows_codon_counts, df_windows_aa_counts


# %%
# %%time
dfs_windows_codon_counts = []
dfs_windows_aa_counts = []
for region, alignment in zip(regions, alignment_regions):
    df_windows_codon_counts, df_windows_aa_counts = (
        calculate_frequencies_for_each_window(alignment, window_size)
    )
    dfs_windows_codon_counts.append(df_windows_codon_counts)
    dfs_windows_aa_counts.append(df_windows_aa_counts)

# %%
len(dfs_windows_codon_counts[0])

# %%
# %%time
# Hierarchically-clustering
fig_dir = FIGURES_DIR / "codon_frequencies_heatmap_ordered"
criteria_name = "window position"

for criteria in criteria_list:
    visualize.plot_heatmap_ordered(
        data_sources_dfs=dfs_windows_codon_counts[0],
        variable=criteria,
        sources_labels=list(range(len(dfs_windows_codon_counts[0]))),
        source_type="codon",
        criteria=criteria_name,
        dir_path=fig_dir,
    )

# %%
# %%time
# Hierarchically-clustering
fig_dir = FIGURES_DIR / "aa_frequencies_heatmap_ordered"
criteria_name = "window position"

for criteria in ["frequency"]:
    visualize.plot_heatmap_ordered(
        data_sources_dfs=dfs_windows_aa_counts[0],
        variable=criteria,
        sources_labels=list(range(len(dfs_windows_codon_counts[0]))),
        source_type="aa",
        criteria=criteria_name,
        dir_path=fig_dir,
    )


# %% [markdown]
# ### Comparison: plot codon frequencies


# %%
def plot_and_save_frequencies(
    df_counts: list[pd.DataFrame], variable: str, level: str
) -> plt.Figure:
    """Plot and save codon or amino acid frequencies.

    Args:
        df_counts: List of DataFrames containing codon or amino acid counts for each source.
        variable: The name of the variable to plot (e.g., 'frequency', 'count').
        level: 'codon' or 'aa' to specify the level of frequency to plot.

    Returns:
        The generated figure.
    """
    # Replace 'count' with 'counts' and 'frequency' with 'frequencies'
    fig_dir = f"{level}_{variable}".replace("count", "counts").replace(
        "frequency", "frequencies"
    )

    fig_dir_path = FIGURES_DIR / fig_dir
    fig_dir_path.mkdir(parents=True, exist_ok=True)

    df_counts_modified = [
        df[["codon", variable, "aa"]] if level == "codon" else df[["aa", variable]]
        for df in df_counts
    ]

    # Plot the figure
    fig = visualize.plot_frequencies_multiple(
        df_counts_modified,
        sources=regions,
        variable=variable,
        level=level,
        dir_path=fig_dir_path,
    )

    # Show the figure
    plt.show()

    return fig


# %%
# %%time
plot_and_save_frequencies(
    df_counts=df_regions_codon_counts, variable="count", level="codon"
)

# %%
# %%time
for criteria in criteria_list:
    plot_and_save_frequencies(
        df_counts=df_regions_codon_counts, variable=criteria, level="codon"
    )

# %% [markdown]
# ### Comparison: plot amino acid frequencies

# %%
# %%time
fig_aa_counts = plot_and_save_frequencies(
    df_counts=df_regions_aa_counts,
    variable="count",
    level="aa",
)

# %%
# %%time
fig_aa_frequencies = plot_and_save_frequencies(
    df_counts=df_regions_aa_counts,
    variable="frequency",
    level="aa",
)
