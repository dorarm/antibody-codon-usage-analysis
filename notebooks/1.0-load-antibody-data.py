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
# ## Load OAS Antibody Data


# %%
# %load_ext autoreload
# %autoreload 2

# %% tags=["parameters"]
upstream = None
product = None


# %%
import itertools
import logging
from pathlib import Path

import dask
import pandas as pd
from dask.distributed import Client
from IPython.display import display

import src.process_oas_data as oas
from src import config, dask_config

# %% [markdown]
# ### Data download details
# Antibody sequences are obtained from the [Observed Antibody Space (OAS)](https://opig.stats.ox.ac.uk/webapps/oas/) database.
# The original `bulk_download.sh` scripts used in this study are provided in
# `scripts/oas/paired/` and `scripts/oas/unpaired/`.
# See the Observed Antibody Space (OAS) section of `README.md` for download instructions.

# %% [markdown]
# ### Connect to Dask cluster
# Note: for the unpaired data we use larger resources (in addition to the regular resources).
# We can use two clusters in parallel but we prefer to run it one by one (to avoid overloading).

# %%
# %%time
cluster_profile = f"oas_load_{data_type}"
client, cluster = dask_config.init_cluster(profile=cluster_profile)
display(cluster)
display(client)

# %% [markdown]
# ### Get file paths
# Notes:
# - Each dataset (experiment) includes multiple files, referred to as data units
# - The metadata of the data unit is called meta_data_unit
# - The list of metadata of all data units within some dataset is called meta_dataset
# - The DataFrame of all meta_datasets is called df_meta_datasets
#

# %%
DATA_DIR = config.RAW_DATA_DIR / "oas" / data_type
PROCESSED_DATA_DIR = config.PROCESSED_DATA_DIR / "oas" / data_type

# %%
downloads_file_path = config.SCRIPTS_DIR / "oas" / data_type / "bulk_download.sh"
df_data_units = oas.format_downloads_file(downloads_file_path)
df_data_units

# %%
df_data_units = df_data_units.rename(columns={"url": "file_path"})
if config.USE_LOCAL_OAS_FILES:
    # Convert the urls into local paths
    df_data_units["file_path"] = DATA_DIR / (df_data_units["file_name"] + ".csv.gz")
    df_data_units["file_path"] = df_data_units["file_path"].astype(str)

    # Make sure that all these files were downloaded successfully
    csv_files = DATA_DIR.glob("**/*.csv.gz")

    csv_files_details = [
        {"path": str(file), "file_name": file.name} for file in csv_files
    ]
    df_downloaded_files = pd.DataFrame(csv_files_details)

    pd.testing.assert_series_equal(
        df_downloaded_files["path"].sort_values().reset_index(drop=True),
        df_data_units["file_path"].sort_values().reset_index(drop=True),
        check_dtype=False,
        check_names=False,
    )

df_data_units

# %%
datasets_names = list(df_data_units["dataset_name"].unique())
expected_dataset_names = set(datasets_names)
datasets_names

# %%
# Show one file for example
pd.set_option("display.max_columns", None)
pd.read_csv(df_data_units.loc[0, "file_path"], header=1, nrows=100).head()


# %% [markdown]
# ### Process the datasets


# %%
def parse_data_unit(data_unit: pd.Series, chain: str | None = None) -> dict:
    meta_data_unit = oas.parse_data_unit(
        data_unit.file_path,
        data_unit.file_name,
        data_unit.dataset_name,
        PROCESSED_DATA_DIR,
        data_type,
        chain,
    )
    return meta_data_unit


def get_meta_dataset_file_path(dataset_name: str, chain: str | None = None) -> str:
    meta_dataset_file_path = oas.get_meta_dataset_file_name(
        dataset_name, data_type, chain
    )
    return str(PROCESSED_DATA_DIR / dataset_name / meta_dataset_file_path)


def process_meta_dataset(
    dataset_name: str, meta_dataset: list[dict], chain: str | None = None
) -> str:
    df_meta_dataset = oas.process_meta_dataset(meta_dataset, data_type)

    # Save as parquet file
    meta_dataset_file_path = get_meta_dataset_file_path(dataset_name, chain)
    df_meta_dataset.to_parquet(
        meta_dataset_file_path, engine="pyarrow", compression="brotli"
    )

    # Return summary of the dataset
    num_sequences = sum(df_meta_dataset["Total preprocessed sequences"])
    num_sequences_filtered = num_sequences - sum(
        df_meta_dataset["Total preprocessed sequences after filtering"]
    )
    summary_str = (
        f"Done parsing dataset {dataset_name}: {num_sequences_filtered:,} filtered out of {num_sequences:,} sequences in total.\n"
        f"The sum of the original 'Unique sequences' field is: {sum(df_meta_dataset['Unique sequences']):,}\n"
    )
    if data_type == "unpaired":
        # The paired data doesn't include the 'Total sequences' field
        summary_str += f"The sum of the original 'Total sequences' field is: {sum(df_meta_dataset['Total sequences']):,}\n"

    logging.info(summary_str)
    return summary_str


def is_dataset_parsed(dataset_name: str, chain: str | None = None) -> bool:
    return Path(get_meta_dataset_file_path(dataset_name, chain)).exists()


# %%
if data_type == "unpaired":
    # Isolate the datasets with the largest-size files (not necessarily the largest dataset as a whole, but it includes the largest data unit / file), to treat them separately later with larger compute resources
    largest_datasets = [
        "Briney_2019",
        "Soto_2019",
        "Greiff_2017",
        "Waltari_2018",
        "Sevy_2019",
    ]  # Datasets ordered by size (largest first)

    df_data_units_larger = df_data_units[
        df_data_units["dataset_name"].isin(largest_datasets)
    ]
    df_data_units = df_data_units[~df_data_units["dataset_name"].isin(largest_datasets)]

    # Display the new organized datasets
    datasets_names = list(df_data_units["dataset_name"].unique())
    display(datasets_names)

    datasets_names_larger = list(df_data_units_larger["dataset_name"].unique())
    display(datasets_names_larger)


# %%
# Process the datasets
def process_datasets(
    df_data_units: pd.DataFrame, client: Client, chain: str | None = None
) -> tuple[list, list]:
    df_data_units_groupby_dataset = df_data_units.groupby("dataset_name", observed=True)

    tmp_meta_datasets = []  # meta_dataset appended to this list to avoid cancelled futures
    meta_datasets_summary = []
    for dataset_name, df_dataset in df_data_units_groupby_dataset:
        if is_dataset_parsed(dataset_name, chain):
            logging.warning(
                f"Dataset {dataset_name} already parsed, but it will be parsed again now."
            )

        # Parse the dataset, save all its data_units locally as parquet files after relevant processing and get its metadata
        parsing_message = f"Parsing dataset {dataset_name}..."
        dask.distributed.print(parsing_message)
        logging.info(parsing_message)

        tmp_meta_dataset = []  # All meta_data_units (of the dataset) appended to this list
        for _, data_unit in df_dataset.iterrows():
            # Process each data_unit (row) in the dataset
            meta_data_unit = client.submit(parse_data_unit, data_unit, chain)
            tmp_meta_dataset.append(meta_data_unit)

        tmp_meta_datasets.append(tmp_meta_dataset)

        # Parse the list of meta_data_units (save it as parquet file and return summary of the dataset)
        meta_dataset_summary = client.submit(
            process_meta_dataset, dataset_name, tmp_meta_dataset, chain
        )
        meta_datasets_summary.append(meta_dataset_summary)

    return meta_datasets_summary, tmp_meta_datasets


# %%
if data_type == "paired":
    meta_datasets_summary, tmp_meta_datasets = process_datasets(
        df_data_units, client, "heavy"
    )
else:
    meta_datasets_summary, tmp_meta_datasets = process_datasets(df_data_units, client)

# %% [markdown]
# ### Gather results

# %%
meta_datasets_summary_str = client.gather(meta_datasets_summary)
for dataset_summary in meta_datasets_summary_str:
    print(dataset_summary)

# %% [markdown]
# ### Repeat for the light chain (only for the paired data)

# %%
# %%time
if data_type == "paired":
    meta_datasets_summary_light, tmp_meta_datasets_light = process_datasets(
        df_data_units, client, "light"
    )

# %%
# %%time
if data_type == "paired":
    meta_datasets_summary_light_str = client.gather(meta_datasets_summary_light)
    for dataset_summary in meta_datasets_summary_light_str:
        print(dataset_summary)

# %% [markdown]
# ### Close Dask cluster

# %%
# %%time
client.close()
cluster.close()

# %% [markdown]
# ### Repeat for the unpaired data: Connect to new Dask cluster and process the largest datasets separately using cluster with larger resources

# %%
# %%time
if data_type == "unpaired":
    client_large, cluster_large = dask_config.init_cluster(
        profile="oas_load_unpaired_large"
    )
    display(cluster_large)
    display(client_large)

# %%
# %%time
if data_type == "unpaired":
    # Repeat for the larger datasets (only for the unpaired data)
    # Process the larger datasets using the higher-memory cluster
    meta_datasets_summary_larger, tmp_meta_datasets_larger = process_datasets(
        df_data_units_larger, client_large
    )

# %%
# %%time
if data_type == "unpaired":
    meta_datasets_summary_larger_str = client_large.gather(meta_datasets_summary_larger)
    for dataset_summary in meta_datasets_summary_larger_str:
        print(dataset_summary)

# %%
# %%time
if data_type == "unpaired":
    client_large.close()
    cluster_large.close()

# %% [markdown]
# ### Save all meta_datasets in one dataframe

# %%
datasets_folders = PROCESSED_DATA_DIR.glob(
    "*"
)  # Assuming each folder is different dataset/experiment
datasets_folders_details = [
    {"path": str(folder), "dataset_name": folder.name} for folder in datasets_folders
]
df_datasets = pd.DataFrame(datasets_folders_details)
df_datasets

# %%
datasets_names = list(df_datasets["dataset_name"])
assert set(datasets_names) == expected_dataset_names
datasets_names

# %%
print(f"Number of experiments: {len(datasets_names)}")

# %%
# Get the paths to the parquet files with the sequences

# Initialize lists to store file paths
metadata_file_paths = []
data_file_paths_lists = []
datasets_names_ordered_as_metadata = []

for dataset_name in datasets_names:
    # Define the metadata file paths based on data type
    if data_type == "paired":
        metadata_file_name_heavy = f"{dataset_name}_heavy_metadata.parquet"
        metadata_file_path_heavy = (
            PROCESSED_DATA_DIR / dataset_name / metadata_file_name_heavy
        )
        metadata_file_paths.append(metadata_file_path_heavy)
        datasets_names_ordered_as_metadata.append(dataset_name)

        metadata_file_name_light = f"{dataset_name}_light_metadata.parquet"
        metadata_file_path_light = (
            PROCESSED_DATA_DIR / dataset_name / metadata_file_name_light
        )
        metadata_file_paths.append(metadata_file_path_light)
        datasets_names_ordered_as_metadata.append(dataset_name)
    else:
        metadata_file_name = f"{dataset_name}_metadata.parquet"
        metadata_file_path = PROCESSED_DATA_DIR / dataset_name / metadata_file_name
        metadata_file_paths.append(metadata_file_path)
        datasets_names_ordered_as_metadata.append(dataset_name)

    # Use glob to find data files
    data_files_glob = "*processed.parquet"
    data_file_paths_list = list(
        PROCESSED_DATA_DIR.glob(f"{dataset_name}/{data_files_glob}")
    )
    data_file_paths_lists.append(data_file_paths_list)

# Flatten the list of data file paths
data_file_paths = list(itertools.chain.from_iterable(data_file_paths_lists))
data_file_paths[:5]

# %%
metadata_file_paths[:5]

# %%
print(
    f"All {len(datasets_names)} datasets: {datasets_names} include {len(data_file_paths)} files."
)  # Note: for the paired data we split each raw file into two files, one for each chain

# %%
# Read all metadata
df_meta_datasets = []
for metadata_file_path, dataset_name in zip(
    metadata_file_paths, datasets_names_ordered_as_metadata
):
    # Read the metadata dataframe
    df_metadata_file = pd.read_parquet(metadata_file_path, engine="pyarrow")

    # Insert the 'dataset_name' column before the 'Author' column
    # Note: since the Author column isn't exactly the same as the dataset name
    author_idx = df_metadata_file.columns.get_loc(
        "Author"
    )  # Get the current index of 'Author' column
    df_metadata_file.insert(author_idx, "dataset_name", dataset_name)

    # Append the modified dataframe to the list
    df_meta_datasets.append(df_metadata_file)

# Concatenate all the modified dataframes
df_meta_datasets = pd.concat(df_meta_datasets)
df_meta_datasets.head()

# %%
len(df_meta_datasets)

# %%
# Make sure that each data unit has at least one sequence (after the filtering)
df_test = df_meta_datasets[
    df_meta_datasets["Total preprocessed sequences after filtering"] == 0
]
assert df_test.empty

# %%
# Make sure that the order in df_meta_datasets and files glob is the same
assert len(data_file_paths) == len(df_meta_datasets)
df_meta_datasets = df_meta_datasets.sort_values(by="File name").reset_index(drop=True)
file_name_paths = [file_path.stem for file_path in data_file_paths]
data_file_paths = [
    str(file_path) for _, file_path in sorted(zip(file_name_paths, data_file_paths))
]

assert all(
    Path(file_path).name == f"{metadata_file_name}_processed.parquet"
    for metadata_file_name, file_path in zip(
        df_meta_datasets["File name"], data_file_paths
    )
)

# Add file paths to the df_meta_datasets
df_meta_datasets["File path"] = data_file_paths

assert all(
    Path(file_path).parent.name == dataset_name
    for dataset_name, file_path in zip(
        df_meta_datasets["dataset_name"], df_meta_datasets["File path"]
    )
)

df_meta_datasets.head()

# %%
df_meta_datasets["File path"][:5].values

# %%
df_meta_datasets.to_parquet(Path(product["df_meta_datasets"]), index=False)
