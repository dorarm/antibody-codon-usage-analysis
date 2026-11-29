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
# ## Plot Clustering of Antibody Codon Frequencies From Multiple Data Units


# %%
# %load_ext autoreload
# %autoreload 2

# %% tags=["parameters"]
upstream = None
product = None


# %%
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import utils, visualize

# %%
FIGURES_DIR = Path(product["figures"])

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
len(df_meta_datasets_with_counts)

# %%
if df_meta_datasets_with_counts.empty:
    print(
        "Stopping notebook early with sys.exit(0): "
        "upstream produced empty df_meta_datasets_with_counts (aggregated_data), so there is not enough data "
        "for this task to continue. "
        "The remaining cells are being skipped intentionally."
    )
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sys.exit(0)

# %%
df_meta_datasets_with_counts["File path"][:5].values

# %%
all_criteria_values = utils.CRITERIA_TO_COLUMN.keys()
assert criteria_value in all_criteria_values
all_criteria_values

# %%
criteria_column = utils.CRITERIA_TO_COLUMN[criteria_value]
assert df_meta_datasets_with_counts[criteria_column].isna().sum() == 0

# %%
# Show one file for example
example_file = df_meta_datasets_with_counts.iloc[
    0, df_meta_datasets_with_counts.columns.get_loc("File path")
]
if isinstance(example_file, (list, np.ndarray)):
    example_file = example_file[0]
pd.read_parquet(example_file, engine="pyarrow").head()

# %% [markdown]
# ### Filter out the 'None' label

# %%
df_meta_datasets_with_counts = (
    df_meta_datasets_with_counts[
        df_meta_datasets_with_counts[criteria_column] != "None"
    ]
    .reset_index(drop=True)
    .copy()
)
df_meta_datasets_with_counts

# %%
n_rows = len(df_meta_datasets_with_counts)
print(f"df_meta_datasets_with_counts row count after filtering: {n_rows}")

MIN_POINTS = 50
if n_rows < MIN_POINTS:
    print(
        "Stopping notebook early with sys.exit(0): "
        "after filtering, there is not enough data for this task to continue. "
        f"n_rows={n_rows} "
        f"(required at least {MIN_POINTS}). "
        "The remaining cells are being skipped intentionally."
    )
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sys.exit(0)

# %%
codon_counts = df_meta_datasets_with_counts["Codon counts"]
codon_counts[:5]

# %% [markdown]
# ### Get codon frequencies

# %%
# %%time
codon_counts = codon_counts.apply(utils.process_codons_counter)
codon_counts

# %%
# %%time
df_codon_counts = codon_counts.apply(utils.convert_codons_counter_to_detailed_dataframe)
df_codon_counts

# %%
# %%time
df_codon_counts = df_codon_counts.apply(utils.process_codons_detailed_dataframe)
df_codon_counts[:5]

# %% [markdown]
# ### Convert the DataFrames to show also details about amino acids

# %%
df_aa_counts = df_codon_counts.apply(
    utils.convert_processed_codons_detailed_dataframe_to_amino_acids_detailed_dataframe
)
df_aa_counts[:5]

# %%
distance_types = ["jsd"]
criteria_list = ["frequency", "frequency_in_aa", "frequency_in_aa_normalized_by_max"]
df_meta_datasets_with_counts[criteria_column] = df_meta_datasets_with_counts[
    criteria_column
].str.replace("_slash_", "/")

# %% [markdown]
# ### Cluster codon frequencies by criteria (2D)

# %%
cluster_types = ["umap"]

# %%
# %%time
fig_dir = FIGURES_DIR / "codon_frequencies_clustering"
fig_dir.mkdir(exist_ok=True, parents=True)

for cluster_type in cluster_types:
    for criteria in criteria_list:
        print(f"cluster_type={cluster_type}, criteria={criteria}")
        visualize.plot_clustering(
            df_data_units=df_codon_counts,
            variable=criteria,
            criteria=criteria_value,
            labels=df_meta_datasets_with_counts[criteria_column],
            source_type="codon",
            dir_path=fig_dir,
            standardize=True,
            cluster_type=cluster_type,
        )

# %% [markdown]
# ### Cluster amino acid frequencies by criteria (2D)

# %%
# %%time
fig_dir = FIGURES_DIR / "aa_frequencies_clustering"
fig_dir.mkdir(exist_ok=True, parents=True)

for cluster_type in cluster_types:
    for criteria in ["frequency"]:
        print(f"cluster_type={cluster_type}, criteria={criteria}")
        visualize.plot_clustering(
            df_data_units=df_aa_counts,
            variable=criteria,
            criteria=criteria_value,
            labels=df_meta_datasets_with_counts[criteria_column],
            source_type="aa",
            dir_path=fig_dir,
            standardize=True,
            cluster_type=cluster_type,
        )

# %% [markdown]
# ### Compare codon frequencies by criteria: distances of same criteria value vs different criteria values

# %%
n_criteria_values = df_meta_datasets_with_counts[criteria_column].nunique()

if n_criteria_values < 2 or n_criteria_values == n_rows:
    print(
        "Stopping notebook early with sys.exit(0): "
        "Distance comparisons require pairs of data units with "
        "both the same and different criteria values. "
        "The remaining cells are being skipped intentionally."
    )
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sys.exit(0)

# %%
# %%time
fig_dir = FIGURES_DIR / "codon_frequencies_distances_same_vs_different_criteria_values"
fig_dir.mkdir(exist_ok=True, parents=True)

for criteria in criteria_list:
    for distance_type in distance_types:
        print(f"criteria={criteria}, distance_type={distance_type}")
        visualize.plot_combined_distributions(
            df_list=df_codon_counts,
            labels=df_meta_datasets_with_counts[criteria_column],
            variable=criteria,
            criteria=criteria_value,
            distance_type=distance_type,
            title=f"Comparison of distances between same and different {criteria_value} values",
            source_type="codon",
            dir_path=fig_dir,
        )

# %% [markdown]
# ### Compare amino acid frequencies by criteria: distances of same criteria value vs different criteria values

# %%
# %%time
fig_dir = FIGURES_DIR / "aa_frequencies_distances_same_vs_different_criteria_values"
fig_dir.mkdir(exist_ok=True, parents=True)

for criteria in ["frequency"]:
    for distance_type in distance_types:
        print(f"criteria={criteria}, distance_type={distance_type}")
        visualize.plot_combined_distributions(
            df_list=df_aa_counts,
            labels=df_meta_datasets_with_counts[criteria_column],
            variable=criteria,
            criteria=criteria_value,
            distance_type=distance_type,
            title=f"Comparison of distances between same and different {criteria_value} values",
            source_type="aa",
            dir_path=fig_dir,
        )
