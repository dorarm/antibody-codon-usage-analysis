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
# ## Compute Antibody Codon Frequencies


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

from src import utils, visualize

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
df_meta_datasets_with_counts["File path"][:5].values

# %%
criteria_name, criteria_val = utils.extract_criteria(product["nb"])

print(f"Criteria name: {criteria_name}")
print(f"Criteria value: {criteria_val}")

# %%
all_criteria = utils.CRITERIA_TO_COLUMN.keys()
all_criteria

# %%
if (
    criteria_name in product["nb"] and criteria_name in all_criteria
):  # Relevant only for tasks with a criteria grid
    criteria_column = utils.CRITERIA_TO_COLUMN[criteria_name]
    assert df_meta_datasets_with_counts[criteria_column].isna().sum() == 0

    if isinstance(criteria_value, list):
        df_meta_datasets_with_counts = df_meta_datasets_with_counts[
            df_meta_datasets_with_counts[criteria_column].isin(criteria_value)
        ]
    else:
        df_meta_datasets_with_counts = df_meta_datasets_with_counts[
            df_meta_datasets_with_counts[criteria_column] == criteria_value
        ]
    print(len(df_meta_datasets_with_counts))

assert not df_meta_datasets_with_counts.empty, "No data units remain after filtering."

# %%
# Show one file for example
pd.read_parquet(
    df_meta_datasets_with_counts.iloc[
        0, df_meta_datasets_with_counts.columns.get_loc("File path")
    ],
    engine="pyarrow",
).head()

# %%
codon_counts = df_meta_datasets_with_counts["Codon counts"]
codon_counts[:5]

# %%
codon_counts_germline = df_meta_datasets_with_counts["Codon counts germline"]
codon_counts_germline[:5]

# %% [markdown]
# ### Compute total count number

# %%
# %%time
# Initialize a Counter to accumulate the counts
total_codon_counts = Counter()

# Iterate through the list of counters and accumulate the counts
for counter in codon_counts:
    total_codon_counts += utils.remove_none_from_dict(counter)

total_codon_counts

# %%
len(total_codon_counts)

# %%
# %%time
total_codon_counts_germline = Counter()

for counter in codon_counts_germline:
    total_codon_counts_germline += utils.remove_none_from_dict(counter)

total_codon_counts_germline

# %%
len(total_codon_counts_germline)

# %%
total_codon_counts = utils.process_codons_counter(total_codon_counts)
total_codon_counts

# %%
len(total_codon_counts)

# %%
total_codon_counts_germline = utils.process_codons_counter(total_codon_counts_germline)
total_codon_counts_germline

# %%
len(total_codon_counts_germline)

# %% [markdown]
# ### Convert the Counter to a DataFrame and add new columns:
# - `codon`
#   All codons
# - `count`
#   Count for each codon
# - `frequency`
#   Normalization from count number to frequency
# - `aa`
#   The relevant amino acid for each codon
# - `frequency_in_aa`
#   Frequency within each amino acid. It is a normalization within each amino acid codon group,
#       such that the sum of frequencies within each group is 1.
# - `frequency_in_aa_normalized_by_max`
#   Normalization of the frequency within each amino acid by the maximum frequency within each amino acid.
#       It is a normalization within each amino acid codon group, such that the most prevalent codon
#       (the "preferred" one) always gets the number 1.
#
# *DataFrame ordered lexicographically by codon

# %%
pd.set_option("display.max_rows", None)
pd.set_option("display.precision", 20)

# %%
df_codon_counts = utils.convert_codons_counter_to_detailed_dataframe(total_codon_counts)
df_codon_counts

# %%
df_codon_counts_germline = utils.convert_codons_counter_to_detailed_dataframe(
    total_codon_counts_germline
)
df_codon_counts_germline

# %%
total_number_of_codons = df_codon_counts["count"].sum()
print(f"Total number of codons: {total_number_of_codons:,}")
total_number_of_codons_germline = df_codon_counts_germline["count"].sum()
print(f"Total number of codons (germline): {total_number_of_codons_germline:,}")

# %%
df_codon_counts["frequency"].sum()

# %%
df_codon_counts_germline["frequency"].sum()

# %%
df_codon_counts.groupby("aa")["frequency_in_aa"].transform(lambda x: x.sum())

# %%
df_codon_counts_germline.groupby("aa")["frequency_in_aa"].transform(lambda x: x.sum())

# %% [markdown]
# ### Show the preferred codons according to CAI weight (in a table)

# %%
# Display the table with the preferred codons bolded
visualize.visualize_codon_preference(df_codon_counts)

# %%
# Display the table with the preferred codons bolded
visualize.visualize_codon_preference(df_codon_counts_germline)

# %% [markdown]
# ### Save the codon frequencies

# %%
df_meta_datasets_with_counts.to_parquet(
    Path(product["df_meta_datasets_with_counts"]), index=False
)
df_codon_counts.to_parquet(Path(product["df"]), index=False)
df_codon_counts_germline.to_parquet(Path(product["df_germline"]), index=False)
