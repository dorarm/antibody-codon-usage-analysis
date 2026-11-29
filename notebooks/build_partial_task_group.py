# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.1
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# ## Build Partial Task Group


# %%
# %load_ext autoreload
# %autoreload 2

# %% tags=["parameters"]
upstream = None
product = None


# %%
from datetime import datetime

task_names = ", ".join(sorted(upstream.keys()))
timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

print(
    f"Partial build completed successfully for the selected task group: data_type={data_type}, chain={chain}, species={species}."
)
print(f"Included tasks: {task_names}.")
print(f"Completion time: {timestamp}.")
