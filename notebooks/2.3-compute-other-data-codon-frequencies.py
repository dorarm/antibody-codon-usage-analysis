# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.0
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# ## Compute {Other Data} Codon Frequencies


# %%
# %load_ext autoreload
# %autoreload 2


# %% tags=["parameters"]
upstream = None
product = None

# %%
from collections import Counter
from pathlib import Path

import pandas as pd
from IPython.display import display

from src import dna_tables

# %% [markdown]
# ### Get {other data}

# %%
upstream_tasks = [str(key) for key in upstream]
assert len(upstream_tasks) == 1
upstream_task = upstream_tasks[0]
upstream_task

# %%
if "genome" in upstream_task:
    other_data = "genome"
elif "protein-family" in upstream_task:
    other_data = "protein_family"
else:
    raise ValueError(f"Unsupported upstream task: {upstream_task}")

df_cds = pd.read_parquet(Path(upstream[upstream_task]["df"]))
df_cds.to_parquet(Path(product["df_cds"]), index=False)
df_cds

# %% [markdown]
# ### Compute count number of all codons

# %%
if other_data == "genome" or other_data == "protein_family":
    assert (df_cds["seq"].str.len() % 3 == 0).all(), (
        "Some coding sequences have lengths not divisible by 3."
    )
    # Concatenate all DNA sequences into one long string
    combined_sequences = df_cds["seq"].str.cat()
    display(combined_sequences[:500])


# %%
def get_codon_counts(seq: str) -> Counter:
    return Counter(dna_tables.nt_seq2codon_seq_list(seq))


if other_data == "genome" or other_data == "protein_family":
    codon_counts = get_codon_counts(combined_sequences)
    display(codon_counts)

# %%
if other_data == "genome" or other_data == "protein_family":
    print(len(codon_counts))

# %%
if other_data == "genome" or other_data == "protein_family":
    # Make sure that all codons are in the Counter
    all_codons = dna_tables.CODON_2_AA.keys()
    tmp_codon_counts = Counter({codon: 0 for codon in all_codons})
    tmp_codon_counts.update(codon_counts)
    codon_counts = tmp_codon_counts
    display(codon_counts)

# %%
if other_data == "genome" or other_data == "protein_family":
    print(len(codon_counts))

# %% [markdown]
# ### Add normalization from count number to frequency
# Note: To avoid code duplication, we use a list of DataFrames (even if it contains only one DataFrame)

# %%
if other_data == "genome" or other_data == "protein_family":
    # Convert the Counter to a pandas DataFrame
    df_codon_counts = pd.DataFrame(codon_counts.items(), columns=["codon", "count"])
    dfs = [df_codon_counts]
    dfs_description = [other_data]

# %%
total_number_of_codons = [None] * len(dfs)
for i, df in enumerate(dfs):
    total_number_of_codons[i] = df["count"].sum()
    print(f"Total number of {dfs_description[i]} codons: {total_number_of_codons[i]:,}")

# %%
# Normalize
for i, df in enumerate(dfs):
    df["frequency"] = df["count"] / total_number_of_codons[i]
    display(df)

# %%
for df in dfs:
    print(df["frequency"].sum())

# %% [markdown]
# ### Add the relevant amino acid for each codon

# %%
for df in dfs:
    df["aa"] = df["codon"].replace(dna_tables.CODON_2_AA)
    display(df)

# %% [markdown]
# ### Add frequency within each amino acid
# It is a normalization within each amino acid codon group, such that the sum of frequencies within each group is 1.

# %%
for df in dfs:
    df["frequency_in_aa"] = df.groupby("aa")["count"].transform(lambda x: x / x.sum())
    display(df)

# %%
for df in dfs:
    display(df.groupby("aa")["frequency_in_aa"].transform(lambda x: x.sum()))

# %% [markdown]
# ### Add normalization of the frequency within each amino acid by the maximum frequency within each amino acid
# It is a normalization within each amino acid codon group, such that the most prevalent codon (the "preferred" one) always gets the number 1.

# %%
for df in dfs:
    df["frequency_in_aa_normalized_by_max"] = df.groupby("aa")["count"].transform(
        lambda x: x / x.max()
    )
    display(df)

# %% [markdown]
# ### Order the dataframe lexicographically by codon

# %%
pd.set_option("display.max_rows", None)
pd.set_option("display.precision", 20)

# %%
for i, _ in enumerate(dfs):
    dfs[i] = dfs[i].sort_values(by="codon").reset_index(drop=True)
    display(dfs[i])

# %% [markdown]
# ### Save the codon frequencies

# %%
if other_data == "genome" or other_data == "protein_family":
    dfs[0].to_parquet(Path(product["df"]), index=False)
else:
    raise ValueError(f"Unsupported data source: {other_data}")
