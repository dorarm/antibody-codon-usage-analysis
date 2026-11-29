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
# ## Compute Antibody Codon Counts for each Data Unit


# %%
# %load_ext autoreload
# %autoreload 2

# %% tags=["parameters"]
upstream = None
product = None


# %%
from collections import Counter
from pathlib import Path

import dask.dataframe as dd
import pandas as pd
from IPython.display import display

from src import dask_config, dna_tables, utils

# %% [markdown]
# ### Connect to Dask cluster

# %%
# %%time
cluster_profile = f"oas_codon_counts_{data_type}"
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
df_meta_datasets = pd.read_parquet(Path(upstream[upstream_task]["df_meta_datasets"]))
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
df_meta_datasets = df_meta_datasets.reset_index()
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
df_meta_datasets["File path"][:5].values

# %% [markdown]
# ### Get the antibody sequences data

# %%
# Show one file for example
pd.read_parquet(df_meta_datasets.loc[0, "File path"], engine="pyarrow").head()

# %%
# %%time
# Read all parquet files into separate Dask DataFrames
dfs = [
    dd.read_parquet(
        file, engine="pyarrow", columns=["sequence_in_frame", "germline_in_frame"]
    )
    for file in df_meta_datasets["File path"]
]

# %% [markdown]
# ### Count codons in each file (for sequence_in_frame and also germline_in_frame since later we will compare to germline sequences)


# %%
def compute_codon_counts(partition):
    # Process each partition and return codon counts
    # Concatenate all DNA sequences into one long string
    combined_sequences = partition.str.cat()
    return Counter(dna_tables.nt_seq2codon_seq_list(combined_sequences))


def get_codon_counts(sequences: dd.Series) -> Counter:
    # Map the compute_codon_counts function to each partition
    codon_counts = sequences.map_partitions(
        compute_codon_counts, meta=("counts", "object")
    )

    # Compute the result
    computed_counts = codon_counts.compute()

    # Aggregate the codon counts from all partitions
    aggregated_counts = Counter()
    for count in computed_counts:
        aggregated_counts += utils.remove_none_from_dict(count)

    return aggregated_counts


# %%
# %%time
# Get codon counts for each DataFrame
sequences_in_frame = [df["sequence_in_frame"] for df in dfs]
codon_counts = client.map(get_codon_counts, sequences_in_frame)

# %%
# %%time
germlines_in_frame = [df["germline_in_frame"] for df in dfs]
codon_counts_germline = client.map(get_codon_counts, germlines_in_frame)

# %% [markdown]
# ### Gather codon counts

# %%
# %%time
codon_counts = client.gather(codon_counts)
codon_counts[:5]

# %%
# %%time
codon_counts_germline = client.gather(codon_counts_germline)
codon_counts_germline[:5]

# %% [markdown]
# ### Close Dask Cluster

# %%
# %%time
client.close()
cluster.close()

# %% [markdown]
# ### Save all codon counts in the dataframe of df_meta_datasets

# %%
df_meta_datasets["Codon counts"] = codon_counts
df_meta_datasets["Codon counts"]

# %%
df_meta_datasets["Codon counts germline"] = codon_counts_germline
df_meta_datasets["Codon counts germline"]

# %%
df_meta_datasets.to_parquet(Path(product["df_meta_datasets_with_counts"]), index=False)
