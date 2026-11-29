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
# ## Aggregate Antibody Data Units
# Such that for each unique (dataset, subject) pair there is only one aggregated data unit


# %%
# %load_ext autoreload
# %autoreload 2

# %% tags=["parameters"]
upstream = None
product = None


# %%
import sys
from collections import Counter
from collections.abc import Callable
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
# ### Filter to work only with data units that have Subject data

# %%
df_meta_datasets_with_counts = df_meta_datasets_with_counts[
    df_meta_datasets_with_counts["Subject"] != "no"
].copy()
df_meta_datasets_with_counts

# %%
n_rows = len(df_meta_datasets_with_counts)
print(f"df_meta_datasets_with_counts row count after filtering: {n_rows}")

if n_rows == 0:
    print(
        "Stopping notebook early with sys.exit(0): "
        "after filtering, there is not enough data for this task to continue. "
        f"n_rows={n_rows} "
        "(required at least 1). "
        "The remaining cells are being skipped intentionally."
    )
    # Write an empty parquet before exiting so the task still materializes its declared products.
    # This keeps the task marked as successful when "no data" is an expected outcome, and lets downstream
    # tasks detect the empty input explicitly and exit cleanly by design.
    aggregated_data = pd.DataFrame()
    aggregated_data.to_parquet(
        Path(product["df_meta_datasets_with_counts"]), index=False
    )
    sys.exit(0)


# %% [markdown]
# ### Aggregate data units of the same (dataset, subject) pair

# %%
# Keep only the latest longitudinal time point for each dataset-subject pair

# Apply standardization to 'longitudinal' column
df_meta_datasets_with_counts["Standardized Longitudinal"] = (
    df_meta_datasets_with_counts["Longitudinal"].apply(
        lambda value: utils.standardize_longitudinal_value(
            value, treat_no_as_first_time_point=True
        )
    )
)

# Assert that there are no None values in the 'Standardized Longitudinal' column
assert df_meta_datasets_with_counts["Standardized Longitudinal"].isnull().sum() == 0, (
    "There are rows with None in 'Standardized Longitudinal'"
)

# Sort by Standardized Longitudinal
sorted_data = df_meta_datasets_with_counts.sort_values(
    by="Standardized Longitudinal"
).copy()

# Assign ranks within each (dataset, subject) group
sorted_data["Rank"] = sorted_data.groupby(["dataset_name", "Subject"])[
    "Standardized Longitudinal"
].rank(method="dense")

# Keep all rows with the maximum rank for each (dataset_name, Subject)
sorted_data = sorted_data[
    sorted_data.groupby(["dataset_name", "Subject"])["Rank"].transform("max")
    == sorted_data["Rank"]
]

sorted_data


# %%
def sum_counters(counters):
    total_counter = Counter()
    for counter in counters:
        total_counter += utils.remove_none_from_dict(counter)
    total_counter = utils.process_codons_counter(total_counter)
    return total_counter


# %%
sorted_data.iloc[0]

# %%
sorted_data.columns.tolist()


# %%
# %%time
def aggregate_data(
    data: pd.DataFrame,
    grouping_columns: list[str],
    agg_operations: dict[str, str | Callable[..., object]],
) -> pd.DataFrame:
    """Aggregate data by unique combinations of grouping-column values.

    Args:
        data: Input DataFrame containing data to aggregate.
        grouping_columns: List of columns to group by (e.g., ["dataset_name", "Subject"]).
        agg_operations: Dictionary specifying aggregation operations for each field.

    Returns:
        Aggregated DataFrame with one row per unique combination of grouping-column values.
    """
    # Perform aggregation using specified operations
    aggregated_data = data.groupby(grouping_columns).agg(agg_operations).reset_index()

    # Assert that each combination of grouping-column values appears only once
    assert aggregated_data[grouping_columns].duplicated().sum() == 0, (
        "Aggregation failed: Duplicate combinations of grouping-column values found."
    )

    # Remove duplicates and sort them consistently
    for field, operation in agg_operations.items():
        if operation == list:
            aggregated_data[field] = aggregated_data[field].apply(
                lambda x: sorted(set(x), key=str) if isinstance(x, list) else x
            )

    return aggregated_data


grouping_columns = ["dataset_name", "Subject"]

# Define the aggregation operations for each field
agg_operations = {
    "index": list,
    "File name": list,
    "Run": list,
    "Link": list,
    "Author": list,
    "Species": list,
    "BSource": list,
    "BType": list,
    "Longitudinal": list,
    "Age": list,
    "Disease": list,
    "Vaccine": list,
    "Chain": list,
    "Unique sequences": "sum",
    "Isotype": list,
    "Total preprocessed sequences": "sum",
    "Total preprocessed sequences after filtering": "sum",
    "Average v_region length": list,
    "Total True stop_codon": "sum",
    "Total False stop_codon": "sum",
    "Total Null stop_codon": "sum",
    "Total True vj_in_frame": "sum",
    "Total False vj_in_frame": "sum",
    "Total Null vj_in_frame": "sum",
    "Total True v_frameshift": "sum",
    "Total False v_frameshift": "sum",
    "Total Null v_frameshift": "sum",
    "Total True productive": "sum",
    "Total False productive": "sum",
    "Total Null productive": "sum",
    "Total True complete_vdj": "sum",
    "Total False complete_vdj": "sum",
    "Total Null complete_vdj": "sum",
    "File path": list,
    "Codon counts": sum_counters,
    "Codon counts germline": sum_counters,
    "Standardized Longitudinal": list,
    "Rank": list,
}

if data_type == "unpaired":
    agg_operations = {
        **agg_operations,
        "Average c_region length": list,
        "Organism": list,
        "Total sequences": "sum",
        "Total sequences without Redundancy": "sum",
        "Total sequences with Redundancy": "sum",
        "Total sequences with Null Redundancy": "sum",
        "Total Redundancy": "sum",
    }

aggregated_data = aggregate_data(sorted_data, grouping_columns, agg_operations)
aggregated_data

# %%
print(f"Number of rows in aggregated_data: {len(aggregated_data)}")


# %%
def convert_single_item_lists_to_scalars(df):
    for column in df.columns:
        if df[column].apply(lambda x: isinstance(x, list) and len(x) == 1).all():
            df[column] = df[column].apply(lambda x: x[0])
    return df


aggregated_data = convert_single_item_lists_to_scalars(aggregated_data)
aggregated_data

# %%
# Check if any value in each column is a list
columns_with_lists = [
    column
    for column in aggregated_data.columns
    if aggregated_data[column].apply(lambda x: isinstance(x, list)).any()
]

print("Columns with list values:", columns_with_lists)


# %%
# Remove rows with lists of more than one element in 'Age' and 'Vaccine' columns
rows_removed_per_column = {}
for column in ["Age", "Vaccine"]:
    initial_row_count = len(aggregated_data)

    # Remove rows where the column has a list with more than one element
    aggregated_data = aggregated_data[
        ~aggregated_data[column].apply(lambda x: isinstance(x, list) and len(x) > 1)
    ]

    rows_removed_per_column[column] = initial_row_count - len(aggregated_data)

for column, count in rows_removed_per_column.items():
    print(f"Number of rows removed for column '{column}': {count}")

aggregated_data = convert_single_item_lists_to_scalars(aggregated_data)
aggregated_data


# %%
aggregated_data = aggregated_data.reset_index(drop=True)
aggregated_data

# %% [markdown]
# ### Save the aggregated data units

# %%
aggregated_data.to_parquet(Path(product["df_meta_datasets_with_counts"]), index=False)
