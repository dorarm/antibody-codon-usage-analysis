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
# ## Filter Antibody Data Units


# %%
# %load_ext autoreload
# %autoreload 2

# %% tags=["parameters"]
upstream = None
product = None


# %%
from pathlib import Path

import pandas as pd

from src import utils

# %% [markdown]
# ### Get the metadata of the antibody sequences data with codon counts

# %%
upstream_tasks = [str(key) for key in upstream]
assert len(upstream_tasks) == 1
upstream_task = upstream_tasks[0]
upstream_task

# %%
df_meta_datasets_with_counts = pd.read_parquet(
    Path(upstream[upstream_task]["df_meta_datasets_with_counts"])
)
df_meta_datasets_with_counts

# %%
df_meta_datasets_with_counts["Chain"].unique().tolist()

# %%
len(df_meta_datasets_with_counts)

# %%
df_meta_datasets_with_counts["File path"][:5].values

# %% [markdown]
# ### Filter to work only with the requested species and chain

# %%
print(f"Chain: {chain}")
print(f"Species: {species}")

# %%
# Note: the original paired data units contain both chains, but we split each data unit into two data units
df_meta_datasets_with_counts = df_meta_datasets_with_counts[
    df_meta_datasets_with_counts["Chain"].str.lower() == chain
].copy()
len(df_meta_datasets_with_counts)

# %%
df_meta_datasets_with_counts.loc[:, "Species"] = df_meta_datasets_with_counts[
    "Species"
].replace(utils.SPECIES_TO_STR)

if data_type == "paired":
    df_meta_datasets_with_counts = df_meta_datasets_with_counts[
        df_meta_datasets_with_counts["Species"].str.lower() == species
    ]
else:
    df_meta_datasets_with_counts = df_meta_datasets_with_counts[
        (df_meta_datasets_with_counts["Species"].str.lower() == species)
        | (df_meta_datasets_with_counts["Organism"].str.lower() == species)
    ]
len(df_meta_datasets_with_counts)

# %% [markdown]
# ### Filter to work only with the relevant B-cell types: filter immature B-cells

# %%
df_meta_datasets_with_counts = df_meta_datasets_with_counts[
    df_meta_datasets_with_counts["BType"] != "Immature-B-Cells"
]
assert not df_meta_datasets_with_counts.empty, "No data units remain after filtering."
len(df_meta_datasets_with_counts)

# %%
num_data_units = len(df_meta_datasets_with_counts)
datasets_names = set(df_meta_datasets_with_counts["dataset_name"])
num_datasets = len(datasets_names)
print(f"All {num_datasets} datasets: {datasets_names} include {num_data_units} files.")

# %%
num_seq_before_filtering = sum(
    df_meta_datasets_with_counts["Total preprocessed sequences"]
)
num_seq_after_filtering = sum(
    df_meta_datasets_with_counts["Total preprocessed sequences after filtering"]
)
num_seq_filtered = num_seq_before_filtering - num_seq_after_filtering
print(
    f"{num_seq_filtered:,} sequences were filtered:\n"
    f"All {num_datasets} datasets include {num_seq_before_filtering:,} sequences before filtering "
    f"and {num_seq_after_filtering:,} sequences after filtering."
)

# %%
df_meta_datasets_with_counts["File path"][:5].values

# %%
# Show one file for example
pd.read_parquet(
    df_meta_datasets_with_counts.iloc[0]["File path"], engine="pyarrow"
).head()

# %% [markdown]
# ### Save the filtered data units

# %%
df_meta_datasets_with_counts.to_parquet(
    Path(product["df_meta_datasets_with_counts"]), index=False
)
