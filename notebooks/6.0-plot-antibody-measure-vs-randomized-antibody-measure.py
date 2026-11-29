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
# ## Plot Antibody Measure vs Randomized Antibody Measure


# %%
# %load_ext autoreload
# %autoreload 2

# %% tags=["parameters"]
upstream = None
product = None


# %%
import json
import sys
import time
from pathlib import Path

import codonbias as cb
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from IPython.display import display
from matplotlib.ticker import MaxNLocator

from src import config, dask_config, utils, visualize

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
MIN_SEQS = num_samples
if num_seq_after_filtering < MIN_SEQS:
    print(
        "Stopping notebook early with sys.exit(0): "
        "after filtering, there is not enough data for this task to continue. "
        f"num_seq_after_filtering={num_seq_after_filtering:,} "
        f"(required at least {MIN_SEQS:,}). "
        "The remaining cells are being skipped intentionally."
    )
    # Create dummy products such that ploomber build won't fail
    FIGURES_DIR = Path(product["figures"])
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if "p_value" in product:
        with open(product["p_value"], "w") as f:
            json.dump({}, f)

    sys.exit(0)

# %%
assert num_samples <= num_seq_after_filtering
num_samples

# %%
num_repetitions = config.NUM_RANDOMIZATION_REPETITIONS
num_repetitions

# %%
# Show one file for example
pd.read_parquet(df_meta_datasets["File path"].values[0])

# %% [markdown]
# ### Connect to Dask cluster

# %%
# %%time
if data_type == "paired":
    cluster_profile = "sample_data_small"
else:
    cluster_profile = "sample_data_large"
client, cluster = dask_config.init_cluster(profile=cluster_profile)

display(cluster)
display(client)

# %% [markdown]
# ### Sample sequences from all datasets

# %%
df_meta_datasets["File path"][:5].values

# %%
df_meta_datasets["Total preprocessed sequences after filtering"].sum()

# %%
df_meta_datasets["Total preprocessed sequences after filtering"]

# %%
# %%time
file_paths_list = df_meta_datasets["File path"].tolist()
num_rows_per_file_list = df_meta_datasets[
    "Total preprocessed sequences after filtering"
].tolist()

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

sampled_sequences_dfs[:5]

# %%
sampled_sequences_dfs["file_path"].values[:5]

# %%
sampled_sequences_dfs["sequence_in_frame"].tolist()[:5]

# %% [markdown]
# ### Calculate the measure for the entire sequences

# %%
measure_type

# %%
measure_label = measure_type.upper()
measure_label

# %%
if measure_type == "enc":
    # Effective number of codons (ENC)
    measure = cb.scores.EffectiveNumberOfCodons()
elif measure_type == "dcbs":
    # Directional codon bias score (DCBS)
    measure = cb.scores.RelativeCodonBiasScore(
        directional=True, mean="arithmetic", pseudocount=0
    )
else:
    raise ValueError

# %%
# %%time
seqs, seqs_aa = utils.preprocess_sequences(
    sampled_sequences_dfs["sequence_in_frame"].tolist(),
    sampled_sequences_dfs["sequence_in_frame_aa"].tolist(),
)
seq_scores = measure.get_score(seqs)

fig_measure_values = plt.figure()
sns.histplot(seq_scores, bins=50)
plt.xlabel(f"{measure_label} value")
plt.ylabel("Number of sequences")
plt.title(f"{measure_label} values")
plt.show()

# Save the figure
dir_path = product["figures"]
fig_name = f"histogram_of_{measure_label}_values"
visualize.save_figure(fig_measure_values, dir_path, fig_name)

# %%
# %%time
# Concatenate the sequences into one long string
concatenated_seqs = "".join(seqs)
# Compute the measure of the total sequences together
concatenated_seqs_measure = measure.get_score(concatenated_seqs)
concatenated_seqs_measure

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
# ### Compare observed and dinucleotide-randomized antibody measures


# %%
# %%time
def randomize_and_compute_measure(seq_list, seq_aa_list, iteration, base_seed=42):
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
    concatenated_randomized_seqs = "".join(randomized_seqs)
    measure_value = measure.get_score(concatenated_randomized_seqs)

    total_differences = sum(differences)  # Sum of differences across all sequences
    return measure_value, total_differences


# Repeat the randomization and measure computation process
randomized_measure_values = []
differences_list = []
for iteration in range(num_repetitions):
    start_time = time.time()
    measure_value, total_differences = randomize_and_compute_measure(
        seqs, seqs_aa, iteration
    )
    end_time = time.time()
    elapsed_time = (end_time - start_time) / 60.0  # Calculate elapsed time in minutes
    print(f"Finished iteration #{iteration} in {elapsed_time:.2f} minutes.")
    randomized_measure_values.append(measure_value)
    differences_list.append(total_differences)

# %%
p_value = visualize.plot_measure_values(
    randomized_measure_values, concatenated_seqs_measure, measure_label, dir_path
)
p_value

# %%
# Visualization of differences
fig_randomized_sequences_number_of_differences = plt.figure()
sns.histplot(differences_list, color="salmon", label="Differences")
plt.title("Nucleotide differences in randomized sequences")
plt.xlabel("Number of nucleotide differences")
plt.ylabel("Count")
# Adjust y-axis to display integer labels
plt.gca().yaxis.set_major_locator(MaxNLocator(integer=True))
plt.legend()
plt.show()

# Save the figure
fig_name = "histogram_of_number_of_differences_of_randomized_sequences"
visualize.save_figure(
    fig_randomized_sequences_number_of_differences, dir_path, fig_name
)

# %% [markdown]
# ### Close Dask cluster

# %%
# %%time
client.close()
cluster.close()

# %% [markdown]
# ### Save the p-value result

# %%
# Save the p-value to a JSON file
with open(product["p_value"], "w") as f:
    json.dump({"p_value": p_value}, f)
