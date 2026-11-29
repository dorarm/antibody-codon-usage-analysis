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
# ## Plot Aggregate JSD Values


# %%
# %load_ext autoreload
# %autoreload 2


# %% tags=["parameters"]
upstream = None
product = None


# %%
import json
import re
import sys
from pathlib import Path

from src import visualize

# %% [markdown]
# ### Get the JSD values

# %%
upstream_keys = list(upstream.keys())
first_upstream_key = upstream_keys[0]
is_upstream_grid = "*" in first_upstream_key
assert is_upstream_grid

# %%
second_upstream_key = upstream_keys[1]
is_upstream_grid = "*" in second_upstream_key
assert not is_upstream_grid

# %%
first_upstream_dict = upstream[first_upstream_key]
upstream_tasks = list(first_upstream_dict.keys()) + [second_upstream_key]
upstream_tasks

# %%
upstream_dict = upstream.copy()
upstream_dict.update(first_upstream_dict)
del upstream_dict[first_upstream_key]
upstream_dict

# %%
jsd_paths = []
for upstream_task in upstream_tasks:
    upstream_task_dict = upstream_dict[upstream_task]
    jsd_paths.append(upstream_task_dict["jsd"])

jsd_paths

# %%
# Extract protein family names or "antibody" using regex
protein_families = []
for path in jsd_paths:
    match = re.search(
        r"4\.3-plot-(.*?)-protein-family-(.*?)-vs-genome-codon-frequencies|4\.0-plot-(.*?)-vs-genome-codon-frequencies",
        path,
    )
    assert match is not None, f"Unexpected JSD path: {path}"

    # Extract the protein family name or use "Antibodies"
    protein_families.append(
        match.group(2)
        if match.group(2)
        else match.group(3).capitalize().replace("Antibody", "Antibodies")
    )

print(protein_families)


# %%
def aggregate_jsd_values(jsd_values_paths):
    """Read JSD values from JSON files and aggregate them."""
    jsd_values = []
    for jsd_value_path in jsd_values_paths:
        with open(jsd_value_path, "r") as f:
            data = json.load(f)

        if "jsd" not in data:
            print(
                "Stopping early with sys.exit(0): "
                f"dummy or invalid JSD file found: {jsd_value_path}. "
                "The remaining aggregation is being skipped intentionally."
            )
            # Create dummy products such that ploomber build won't fail
            FIGURES_DIR = Path(product["figures"])
            FIGURES_DIR.mkdir(parents=True, exist_ok=True)
            sys.exit(0)

        jsd_values.append(data["jsd"])

    return jsd_values


# %%
jsd_values = aggregate_jsd_values(jsd_paths)
jsd_values

# %%
# Create dictionary
jsd_dict = dict(zip(protein_families, jsd_values))

print(jsd_dict)

# %% [markdown]
# ### Visualize the JSD values in a bar plot

# %%
visualize.plot_jsd_barplot(jsd_dict=jsd_dict, dir_path=product["figures"])
