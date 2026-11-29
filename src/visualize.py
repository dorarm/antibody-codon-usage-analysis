import copy
import logging
import math
import pickle
import random
import sys
import warnings
from datetime import datetime
from itertools import combinations
from pathlib import Path
from time import perf_counter

import cairosvg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
import umap
from bokeh.core.properties import value as bokeh_value
from bokeh.io import export_png, export_svg, output_notebook, show
from bokeh.models import ColumnDataSource, FactorRange, LabelSet
from bokeh.plotting import figure
from IPython.display import HTML, Markdown, display
from matplotlib import gridspec
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MaxNLocator
from matplotlib.transforms import blended_transform_factory
from PIL import Image
from scipy.spatial.distance import pdist, squareform
from scipy.stats import hypergeom, mannwhitneyu
from sklearn.cluster import DBSCAN
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src import dna_tables, utils

# Figure dimensions in inches
MATPLOTLIB_PAD_INCHES = 0.07
FIG_SMALL_SINGLE_COL_WIDTH = 2.24  # 5.7 cm -> 2.24 inches
FIG_SINGLE_COL_WIDTH = 3.5  # 89 mm -> 3.5 inches
FIG_MEDIUM_WIDTH = 4.76  # 12.1 cm -> 4.76 inches
FIG_FULL_WIDTH = 7.24  # 18.4 cm -> 7.24 inches
FIG_MAX_HEIGHT = 6.69  # 170 mm -> 6.69 inches

# Global configuration for all visualizations
plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 6,
        "figure.titlesize": 6,
        "axes.labelsize": 6,
        "axes.titlesize": 6,
        "axes.titlepad": 2,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "legend.title_fontsize": 6,
        "legend.edgecolor": "black",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# Colors from ColorBrewer 3-class PuBu (colorbrewer2.org)
colorbrewer_pubu_3 = ["#ece7f2", "#a6bddb", "#2b8cbe"]
colorbrewer_pubu_2 = colorbrewer_pubu_3[1:3]  # Choose only two colors

# Colors from ColorBrewer 3-class RdYlBu (colorbrewer2.org)
colorbrewer_rdylbu_3 = ["#fc8d59", "#ffffbf", "#91bfdb"]
colorbrewer_rdylbu_2 = [
    colorbrewer_rdylbu_3[0],
    colorbrewer_rdylbu_3[2],
]  # Choose only two colors

# Colors from ColorBrewer 3-class PuOr (colorbrewer2.org)
colorbrewer_puor_3 = ["#f1a340", "#f7f7f7", "#998ec3"]
colorbrewer_puor_2 = [
    colorbrewer_puor_3[0],
    colorbrewer_puor_3[2],
]  # Choose only two colors

# Colors from ColorBrewer 3-class Set2 (colorbrewer2.org)
colorbrewer_set2_3 = ["#66c2a5", "#fc8d62", "#8da0cb"]
colorbrewer_set2_2 = [
    colorbrewer_set2_3[0],
    colorbrewer_set2_3[2],
]  # Choose only two colors

# Define a colorblind-friendly palette
colorblind_palette_2 = sns.color_palette("colorblind", n_colors=2)
colorblind_palette_3 = sns.color_palette("colorblind", n_colors=3)
colorblind_palette_4 = sns.color_palette("colorblind", n_colors=4)
colorblind_palette_10 = sns.color_palette("colorblind", n_colors=10)


def capitalize_first_word(text: str) -> str:
    return (text[0].upper() + text[1:]).replace("_", " ")


def plot_frequencies(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    source1: str,
    source2: str,
    variable: str,
    level: str,
    annotation_text: str | None = None,
    dir_path: str | None = None,
    additional_fig_name: str | None = None,
) -> plt.Figure:
    """Plot codon or amino acid frequencies.

    Args:
        df1: DataFrame containing columns 'codon'/'aa', 'frequency' for the first dataset.
        df2: DataFrame containing columns 'codon'/'aa', 'frequency' for the second dataset.
        source1: Label for the first data source in the legend.
        source2: Label for the second data source in the legend.
        variable: The name of the variable to plot (e.g., 'frequency').
        level: 'codon' or 'aa' to specify the level of frequency to plot.
        annotation_text: Text to annotate the plot.
        dir_path: Path to save the plot as an SVG file.
        additional_fig_name: Additional name to append to the saved figure.
    """
    assert level in ["codon", "aa"], "Level must be either 'codon' or 'aa'"

    # Merge the two DataFrames on the specified level
    variable1 = f"{variable}1"
    variable2 = f"{variable}2"
    df1 = df1.rename(columns={variable: variable1})
    df2 = df2.rename(columns={variable: variable2})

    if level == "codon":
        # Ensure 'aa' column exists for codon level
        if "aa" not in df1.columns or "aa" not in df2.columns:
            raise ValueError(
                "DataFrames must contain 'aa' column when level is 'codon'"
            )

        df = pd.merge(df1, df2, on=["codon", "aa"])

        # Sort the DataFrame by the specified level to group entries together
        df = df.sort_values(by=["aa", "codon"])

        # Create gaps in the DataFrame for visual separation
        gap_entries = []
        unique_aa = df["aa"].unique()
        for i, aa in enumerate(unique_aa[:-1]):  # Exclude the last amino acid
            gap_entries.append(
                {level: f"gap_{i}", "aa": aa, variable1: np.nan, variable2: np.nan}
            )

        gaps = pd.DataFrame(gap_entries)

        # Insert gaps into the DataFrame
        df_with_gaps = (
            pd.concat([df, gaps]).sort_values(by=["aa", level]).reset_index(drop=True)
        )
    else:
        df = pd.merge(df1, df2, on=[level])
        df_with_gaps = df.sort_values(by=[level])

    # Melt the DataFrame for easier plotting
    id_vars = [level, "aa"] if level == "codon" else [level]
    df_melted = df_with_gaps.melt(
        id_vars=id_vars, var_name="source", value_name="variable"
    )

    # Replace source names with source1 and source2 labels
    df_melted["source"] = df_melted["source"].replace(
        {
            variable1: capitalize_first_word(source1),
            variable2: capitalize_first_word(source2),
        }
    )

    if level == "codon":
        fig_width = FIG_FULL_WIDTH - MATPLOTLIB_PAD_INCHES
        fig_height = FIG_MAX_HEIGHT / 5 - MATPLOTLIB_PAD_INCHES
    else:
        fig_width = FIG_FULL_WIDTH / 3 - MATPLOTLIB_PAD_INCHES
        fig_height = FIG_MAX_HEIGHT / 5 - MATPLOTLIB_PAD_INCHES
    fig = plt.figure(figsize=(fig_width, fig_height))

    if "protein family" in source1 or "protein family" in source2:
        palette_color1 = colorblind_palette_10[9]
        palette_color2 = colorblind_palette_10[1]
    elif "germline" in source1 or "germline" in source2:
        palette_color1 = colorblind_palette_10[0]
        palette_color2 = colorblind_palette_10[7]
    else:
        palette_color1 = colorblind_palette_10[0]
        palette_color2 = colorblind_palette_10[1]
    palette = [palette_color1, palette_color2]

    # Plot the frequencies grouped by the specified level
    ax = sns.barplot(
        x=level, y="variable", hue="source", data=df_melted, palette=palette
    )

    xlabel = "Amino acid" if level == "aa" else "Codon"
    if variable == "frequency":
        ylabel = "Frequency"
    elif variable == "frequency_in_aa":
        ylabel = "Frequency within\namino acid"
    elif variable == "frequency_in_aa_normalized_by_max":
        ylabel = "CAI weight"
    else:
        ylabel = "Count"

    if level == "codon":
        plt.xlabel(xlabel, labelpad=11.4)  # Lower the xlabel
    else:
        plt.xlabel(xlabel)
        current_ticks = ax.get_xticks()
        # Manually set the new limits with extra space
        ax.set_xlim(
            current_ticks[0] - 0.8, current_ticks[-1] + 0.6
        )  # Add some space before the first amino acid and after the last amino acid
    plt.ylabel(ylabel)
    if variable not in ["count", "frequency"]:
        plt.ylim(0, 1)

    ax.yaxis.set_major_locator(
        MaxNLocator(5)
    )  # Automatically sets around 5 ticks on the y-axis

    # Add annotation text
    if annotation_text is not None:
        if level == "codon":
            x_pos = 0.01
        else:
            x_pos = 0.04
        y_pos = 1.18
        plt.text(
            x_pos,
            y_pos,
            annotation_text,
            transform=plt.gca().transAxes,
            verticalalignment="top",
            horizontalalignment="left",
        )

    y_pos = 1.26
    plt.legend(loc="upper left", bbox_to_anchor=(0.67, y_pos), ncol=2, frameon=False)

    # Set fixed locator for x-ticks
    ax.xaxis.set_major_locator(FixedLocator(ax.get_xticks()))

    if level == "codon":
        # Remove tick labels and ticks for gaps
        new_labels = []
        for i, label in enumerate(ax.get_xticklabels()):
            if "gap" in df_with_gaps.iloc[i][level]:
                new_labels.append("")
                ax.xaxis.get_major_ticks()[i].set_visible(False)  # Hide the tick
            else:
                new_labels.append(label.get_text())

        # Add some space between the first/last bars and the y-axis
        ax.set_xlim(-1, len(df_with_gaps))

        # Update the x-tick labels
        ax.set_xticklabels(new_labels)

        # Add annotations for amino acid labels in the middle of each group
        prev_aa = ""
        aa_mid_positions = {}
        for i, aa in enumerate(df_with_gaps["aa"]):
            if "gap" in df_with_gaps[level].iloc[i]:
                continue
            if aa != prev_aa:
                aa_mid_positions[aa] = []
            if aa != "":
                aa_mid_positions[aa].append(i)
            prev_aa = aa

        for aa, positions in aa_mid_positions.items():
            mid_pos = np.mean(positions)
            ax.annotate(
                aa,
                xy=(mid_pos, -0.5),
                xycoords=("data", "axes fraction"),
                ha="center",
                va="top",
                annotation_clip=False,
            )

    # Rotate x-axis labels for better readability
    plt.xticks(rotation=90)

    sns.despine()

    if level == "codon":
        scale_left_right = 0.153727  # Larger --> wider
        scale_top_bottom = 0.257  # Larger --> shorter
    else:
        scale_left_right = -0.03  # Larger --> wider
        scale_top_bottom = 0.3  # Larger --> shorter
    plt.subplots_adjust(
        left=(1 - scale_left_right) * fig.subplotpars.left,
        right=(1 + scale_left_right) * fig.subplotpars.right,
        top=(1 - scale_top_bottom) * fig.subplotpars.top,
        bottom=(1 + scale_top_bottom) * fig.subplotpars.bottom,
    )

    plt.show()

    if dir_path is not None:
        if "protein family" in source1:
            source1 = "protein_family"
        if "protein family" in source2:
            source2 = "protein_family"
        if "antibodies" in source1:
            source1 = "antibodies"
        if "antibodies" in source2:
            source2 = "antibodies"
        if "germline" in source1:
            source1 = "germline"
        if "germline" in source2:
            source2 = "germline"
        fig_name = f"{level}_{variable}_{source1}_vs_{source2}"
        if additional_fig_name is not None:
            fig_name += f"_{additional_fig_name}"
        save_figure(fig, dir_path, fig_name)

    # Show and save only the legend
    # Create a new figure for the legend
    fig_legend = plt.figure(
        figsize=(0.01, 0.01)
    )  # Arbitrary small size such that the legend will be the only element shown in the saved figure (without blank space surrounding)
    ax_legend = fig_legend.add_subplot(111)

    # Extract the legend from the original axis
    ax_legend.legend(
        *ax.get_legend_handles_labels(), loc="center", ncol=2, frameon=False
    )
    ax_legend.axis("off")

    plt.show()

    # Save the legend-only figure
    if dir_path is not None:
        fig_name_legend_only = f"{fig_name}_legend_only"
        save_figure(fig_legend, dir_path, fig_name_legend_only)

    # Show and save the figure without the legend
    ax.get_legend().remove()  # Remove the legend from the current plot

    display(fig)

    if dir_path is not None:
        fig_name_without_legend = f"{fig_name}_without_legend"
        save_figure(fig, dir_path, fig_name_without_legend)

    return fig


def plot_jsd_barplot(jsd_dict: dict[str, float], dir_path: str | None = None) -> None:
    """Plot a bar plot comparing JSD distances between antibodies vs genome and protein families vs genome.

    Args:
        jsd_dict: Dictionary containing categories as keys and JSD values as values.
        dir_path: Path to save the plot as an SVG file.
    """

    # Convert the dictionary into a DataFrame for plotting
    df = pd.DataFrame(
        {"Category": list(jsd_dict.keys()), "Value": list(jsd_dict.values())}
    )

    # Assign a column to distinguish "antibodies" from protein families
    df["Type"] = df["Category"].apply(
        lambda x: "Antibodies" if x == "Antibodies" else "Protein families"
    )

    fig_width = FIG_FULL_WIDTH / 3 - MATPLOTLIB_PAD_INCHES
    fig_height = FIG_MAX_HEIGHT / 5 - MATPLOTLIB_PAD_INCHES
    fig = plt.figure(figsize=(fig_width, fig_height))

    palette = [colorblind_palette_10[9], colorblind_palette_10[0]]

    ax = sns.barplot(x="Category", y="Value", hue="Type", data=df, palette=palette)

    plt.ylabel("JSD distance")
    plt.xlabel("Source (antibody data or protein family data)")

    # Ensure "Antibodies" appears first in the legend
    handles, labels = ax.get_legend_handles_labels()
    legend = ax.legend(
        handles=[handles[1], handles[0]],
        labels=[labels[1], labels[0]],
        loc="upper left",
        bbox_to_anchor=(0.39, 0.99),
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=1,
    )

    # Highlight the antibodies bar with a horizontal line
    ax.axhline(
        y=jsd_dict["Antibodies"] - 0.0024,
        color=palette[1],
        linestyle="--",
        linewidth=0.9,
        zorder=0,
    )
    legend.set_zorder(10)

    scale_left_right = -0.01  # Larger --> wider
    scale_top_bottom = 0.3  # Larger --> shorter
    plt.subplots_adjust(
        left=(1 - scale_left_right) * fig.subplotpars.left,
        right=(1 + scale_left_right) * fig.subplotpars.right,
        top=(1 - scale_top_bottom) * fig.subplotpars.top,
        bottom=(1 + scale_top_bottom) * fig.subplotpars.bottom,
    )

    current_ticks = ax.get_xticks()
    # Get the current bar width (all bars have the same width)
    bar_width = ax.patches[0].get_width()
    # Manually set the new limits with less space
    ax.set_xlim(
        current_ticks[0] - bar_width / 2 - 0.1, current_ticks[-1] + bar_width / 2
    )
    ax.yaxis.set_major_locator(
        MaxNLocator(5)
    )  # Automatically sets around 5 ticks on the y-axis
    plt.xticks(rotation=30, ha="right")
    sns.despine()

    plt.show()

    if dir_path is not None:
        save_figure(fig, dir_path, fig_name="bar_plot_of_jsd_distances")


def plot_frequencies_multiple(
    dfs: list[pd.DataFrame],
    sources: list[str],
    variable: str,
    level: str,
    annotation_text: str | None = None,
    dir_path: str | None = None,
    additional_fig_name: str | None = None,
) -> plt.Figure:
    """Plot codon or amino acid frequencies.

    Args:
        dfs: List of DataFrames containing columns 'codon'/'aa', 'frequency' for each dataset.
        sources: List of labels for each data source in the legend.
        variable: The name of the variable to plot (e.g., 'frequency').
        level: 'codon' or 'aa' to specify the level of frequency to plot.
        annotation_text: Text to annotate the plot.
        dir_path: Path to save the plot as an SVG file.
        additional_fig_name: Additional name to append to the saved figure.
    """
    assert level in ["codon", "aa"], "Level must be either 'codon' or 'aa'"
    assert len(dfs) == len(sources), (
        "The number of dataframes must match the number of sources"
    )

    # Rename columns in each DataFrame
    for i, df in enumerate(dfs):
        dfs[i] = df.rename(columns={variable: f"{variable}_{i + 1}"})

    # Merge all DataFrames on the specified level
    df_merged = dfs[0]
    for df in dfs[1:]:
        df_merged = pd.merge(
            df_merged, df, on=["codon", "aa"] if level == "codon" else [level]
        )

    if level == "codon":
        # Ensure 'aa' column exists for codon level
        if "aa" not in df_merged.columns:
            raise ValueError(
                "DataFrames must contain 'aa' column when level is 'codon'"
            )

        # Sort the DataFrame by the specified level to group entries together
        df_merged = df_merged.sort_values(by=["aa", "codon"])

        # Create gaps in the DataFrame for visual separation
        gap_entries = []
        unique_aa = df_merged["aa"].unique()
        for i, aa in enumerate(unique_aa[:-1]):  # Exclude the last amino acid
            gap_entries.append(
                {
                    level: f"gap_{i}",
                    "aa": aa,
                    **{f"{variable}_{j + 1}": np.nan for j in range(len(dfs))},
                }
            )

        gaps = pd.DataFrame(gap_entries)

        # Insert gaps into the DataFrame
        df_with_gaps = (
            pd.concat([df_merged, gaps])
            .sort_values(by=["aa", level])
            .reset_index(drop=True)
        )
    else:
        df_with_gaps = df_merged.sort_values(by=[level])

    # Melt the DataFrame for easier plotting
    id_vars = [level, "aa"] if level == "codon" else [level]
    df_melted = df_with_gaps.melt(
        id_vars=id_vars, var_name="source", value_name="variable"
    )

    # Replace source names with the provided source labels
    for i, source in enumerate(sources):
        df_melted["source"] = df_melted["source"].replace(
            {f"{variable}_{i + 1}": source}
        )

    # Define a colorblind-friendly palette
    palette = colorblind_palette_10[: len(sources)]

    # Multi-row codon plot with readable amino-acid group spacing
    if level == "codon":
        if variable == "frequency":
            ylabel = "Frequency"
        elif variable == "frequency_in_aa":
            ylabel = "Frequency within\namino acid"
        elif variable == "frequency_in_aa_normalized_by_max":
            ylabel = "CAI weight"
        else:
            ylabel = "Count"

        aas_per_row = 4
        group_gap = 0.6
        bar_width = 0.105

        df_no_gaps = df_with_gaps[
            ~df_with_gaps[level].astype(str).str.startswith("gap")
        ].copy()

        aa_order = list(df_no_gaps["aa"].drop_duplicates())
        aa_chunks = [
            aa_order[i : i + aas_per_row] for i in range(0, len(aa_order), aas_per_row)
        ]

        fig_height = (FIG_MAX_HEIGHT / 4 - MATPLOTLIB_PAD_INCHES) * len(aa_chunks)
        fig, axes = plt.subplots(
            len(aa_chunks),
            1,
            figsize=(FIG_FULL_WIDTH - MATPLOTLIB_PAD_INCHES, fig_height),
            sharey=True,
        )

        if len(aa_chunks) == 1:
            axes = [axes]

        for row_idx, (ax, aa_chunk) in enumerate(zip(axes, aa_chunks)):
            df_row = df_no_gaps[df_no_gaps["aa"].isin(aa_chunk)].copy()

            x_positions = []
            codon_labels = []
            aa_mid_positions = {}

            x = 0
            for aa in aa_chunk:
                aa_df = df_row[df_row["aa"] == aa]
                aa_positions = []

                for _, row in aa_df.iterrows():
                    x_positions.append(x)
                    codon_labels.append(row[level])
                    aa_positions.append(x)
                    x += 1

                aa_mid_positions[aa] = (min(aa_positions) + max(aa_positions)) / 2
                x += group_gap

            source_cols = [f"{variable}_{i + 1}" for i in range(len(sources))]
            n_sources = len(sources)

            for source_idx, (source, source_col) in enumerate(
                zip(sources, source_cols)
            ):
                offsets = (source_idx - (n_sources - 1) / 2) * bar_width
                bar_values = df_row[source_col].values
                bar_x = np.array(x_positions) + offsets

                ax.bar(
                    bar_x,
                    bar_values,
                    width=bar_width,
                    color=palette[source_idx],
                    label=source,
                )

            ax.set_xticks(x_positions)
            ax.set_xticklabels(codon_labels, rotation=90, ha="center", va="top")
            ax.set_xlim(min(x_positions) - 0.6, max(x_positions) + 0.6)

            ax.set_xlabel("")
            ax.set_ylabel(ylabel if row_idx == len(aa_chunks) // 2 else "")

            if variable not in ["count", "frequency"]:
                ax.set_ylim(0, 1)

            for aa, mid_pos in aa_mid_positions.items():
                ax.annotate(
                    aa,
                    xy=(mid_pos, -0.48),
                    xycoords=("data", "axes fraction"),
                    ha="center",
                    va="top",
                    color="black",
                    annotation_clip=False,
                )

            ax.grid(False)

        handles, labels = axes[0].get_legend_handles_labels()
        axes[0].legend(
            handles,
            labels,
            loc="upper left",
            bbox_to_anchor=(0.001, 1.28),
            ncol=len(sources),
            frameon=False,
        )

        axes[-1].set_xlabel("Codon", labelpad=18)

        sns.despine(fig=fig)

        fig.subplots_adjust(left=0.08, right=0.99, top=0.94, bottom=0.11, hspace=0.95)

        plt.show()

        if dir_path is not None:
            fig_name = (
                f"{level}_{variable}_{sources[0]}_vs_{sources[1]}_vs_all_other_regions"
            )
            if additional_fig_name is not None:
                fig_name += f"_{additional_fig_name}"
            save_figure(fig, dir_path, fig_name)

        return fig

    elif level == "aa":
        if variable == "frequency":
            ylabel = "Frequency"
        elif variable == "frequency_in_aa":
            ylabel = "Frequency within\namino acid"
        elif variable == "frequency_in_aa_normalized_by_max":
            ylabel = "CAI weight"
        else:
            ylabel = "Count"

        aas_per_row = 7
        aa_order = list(df_with_gaps["aa"].drop_duplicates())
        aa_chunks = [
            aa_order[i : i + aas_per_row] for i in range(0, len(aa_order), aas_per_row)
        ]

        fig_height = (FIG_MAX_HEIGHT / 4 - MATPLOTLIB_PAD_INCHES) * len(aa_chunks)
        fig, axes = plt.subplots(
            len(aa_chunks),
            1,
            figsize=(FIG_FULL_WIDTH - MATPLOTLIB_PAD_INCHES, fig_height),
            sharey=True,
        )

        if len(aa_chunks) == 1:
            axes = [axes]

        for row_idx, (ax, aa_chunk) in enumerate(zip(axes, aa_chunks)):
            df_row = df_melted[df_melted["aa"].isin(aa_chunk)].copy()

            sns.barplot(
                x="aa",
                y="variable",
                hue="source",
                data=df_row,
                palette=palette,
                width=0.85,
                ax=ax,
            )

            ax.set_xlabel("")
            ax.set_ylabel(ylabel if row_idx == len(aa_chunks) // 2 else "")

            if variable not in ["count", "frequency"]:
                ax.set_ylim(0, 1)

            ticks = ax.get_xticks()
            labels = [label.get_text() for label in ax.get_xticklabels()]
            ax.set_xticks(ticks)
            ax.set_xticklabels(labels, rotation=0)

            if row_idx != 0:
                ax.get_legend().remove()

            ax.grid(False)

        handles, labels = axes[0].get_legend_handles_labels()
        axes[0].legend(
            handles,
            labels,
            loc="upper left",
            bbox_to_anchor=(0.001, 1.28),
            ncol=len(sources),
            frameon=False,
        )

        axes[-1].set_xlabel("Amino acid", labelpad=10)

        sns.despine(fig=fig)

        fig.subplots_adjust(left=0.08, right=0.99, top=0.94, bottom=0.11, hspace=0.75)

        plt.show()

        if dir_path is not None:
            fig_name = (
                f"{level}_{variable}_{sources[0]}_vs_{sources[1]}_vs_all_other_regions"
            )
            if additional_fig_name is not None:
                fig_name += f"_{additional_fig_name}"
            save_figure(fig, dir_path, fig_name)

        return fig

    else:
        raise ValueError("level must be either 'codon' or 'aa'")


def plot_measure_values(
    randomized_measure_values: np.ndarray,
    concatenated_seqs_measure: float,
    measure: str,
    dir_path: str,
) -> float:
    # Calculate the empirical p-value
    if measure == "ENC":
        p_value = sum(
            measure < concatenated_seqs_measure for measure in randomized_measure_values
        ) / len(randomized_measure_values)
    elif measure == "DCBS":
        p_value = sum(
            measure > concatenated_seqs_measure for measure in randomized_measure_values
        ) / len(randomized_measure_values)
    else:
        raise ValueError

    # Calculate mean and median of randomized measure values
    mean_randomized_measure = np.mean(randomized_measure_values)
    median_randomized_measure = np.median(randomized_measure_values)

    # Visualization of measure values
    fig_width = FIG_FULL_WIDTH / 3 - MATPLOTLIB_PAD_INCHES
    fig_height = FIG_MAX_HEIGHT / 5 - MATPLOTLIB_PAD_INCHES
    fig = plt.figure(figsize=(fig_width, fig_height))
    ax = sns.histplot(
        randomized_measure_values,
        color=colorblind_palette_10[9],
        edgecolor=None,
        stat="probability",
        label=f"Randomized (mean = {format_float(mean_randomized_measure)}, median = {format_float(median_randomized_measure)})",
    )

    # Add vertical line for the original measure value
    ax.axvline(
        concatenated_seqs_measure,
        color=colorblind_palette_10[0],
        linestyle="dashed",
        linewidth=0.8,
        label=f"Observed ({format_float(concatenated_seqs_measure)})",
    )

    ax.set_xlabel(f"{measure} value")
    ax.set_ylabel("Frequency")

    ax.yaxis.set_major_locator(
        MaxNLocator(5)
    )  # Automatically sets around 5 ticks on the y-axis

    # Annotate the figure with the p-value
    # Format the p-value
    formatted_p_value = format_p_value(
        p_value, num_repetitions=len(randomized_measure_values)
    )

    # Get current handles and labels
    handles, labels = ax.get_legend_handles_labels()

    # Create a dummy Line2D instance for the p-value label
    p_value_handle = Line2D([], [], color="none", label=formatted_p_value)

    # Append the p-value handle and label last
    handles.append(p_value_handle)
    labels.append(formatted_p_value)

    # Rebuild the legend with the updated labels
    ax.legend(handles=handles, labels=labels, loc="upper center", frameon=False)

    sns.despine()

    scale_left_right = 0.2  # Larger --> wider
    scale_top_bottom = 0  # Larger --> shorter
    plt.subplots_adjust(
        left=(1 - scale_left_right) * fig.subplotpars.left,
        right=(1 + scale_left_right) * fig.subplotpars.right,
        top=(1 - scale_top_bottom) * fig.subplotpars.top,
        bottom=(1 + scale_top_bottom) * fig.subplotpars.bottom,
    )

    plt.show()

    fig_name = f"histogram_of_{measure}_values_observed_vs_randomized"
    save_figure(fig, dir_path, fig_name)

    return p_value


def plot_preferred_codons_line_graph(
    df: pd.DataFrame,
    variable: str,
    to_sort: bool,
    sort_by: str | None,
    title: str,
    source1: str,
    source2: str,
    enc1: float,
    enc2: float,
    dir_path: str | None = None,
    additional_fig_name: str | None = None,
) -> plt.Figure:
    """Plot a line graph comparing preferred codons.

    Args:
        df: DataFrame containing the data.
        variable: Variable to plot on the y-axis.
        to_sort: Boolean indicating whether to sort the data.
        sort_by: Sorting criteria ('source' or 'both').
        title: Title of the plot.
        source1: Name of the first source.
        source2: Name of the second source.
        enc1: ENC value for the first source.
        enc2: ENC value for the second source.
        dir_path: Directory path to save the plot.
        additional_fig_name: Additional figure name for saving the plot.

    Returns:
        The created figure object.
    """
    if to_sort:
        if sort_by == "source":
            df = df.sort_values(by=["source", variable], ascending=[True, False])
        elif sort_by == "both":
            df = df.sort_values(by=["source", variable], ascending=[True, False])
            codon_index = list(range(1, int(len(df) / 2) + 1))
            codon_index = codon_index + codon_index
            df["codon"] = codon_index
        else:
            raise ValueError("Invalid sort_by value. Must be 'source' or 'both'.")

    desired_order = df.loc[df["source"] == source1, "codon"].tolist()

    fig_width = FIG_FULL_WIDTH * 2 / 3 - MATPLOTLIB_PAD_INCHES
    fig_height = FIG_MAX_HEIGHT / 5 - MATPLOTLIB_PAD_INCHES
    fig = plt.figure(figsize=(fig_width, fig_height))
    ax = fig.add_subplot(111)

    if "protein family" in source1 or "protein family" in source2:
        palette_color1 = colorblind_palette_10[9]
        palette_color2 = colorblind_palette_10[1]
    elif "germline" in source1 or "germline" in source2:
        palette_color1 = colorblind_palette_10[0]
        palette_color2 = colorblind_palette_10[7]
    else:
        palette_color1 = colorblind_palette_10[0]
        palette_color2 = colorblind_palette_10[1]

    # Plot the first source
    sns.lineplot(
        data=df[df["source"] == source1],
        x="codon",
        y=variable,
        marker="o",
        markersize=3,
        linestyle="-",
        color=palette_color1,
        alpha=0.6,
        linewidth=1,
        ax=ax,
        label=source1,
    )

    # Plot the second source
    sns.lineplot(
        data=df[df["source"] == source2],
        x="codon",
        y=variable,
        marker="D",
        markersize=3,
        linestyle="--",
        color=palette_color2,
        alpha=0.6,
        linewidth=1,
        ax=ax,
        label=source2,
    )

    ax.set_xlabel("Codon")
    ax.set_ylabel("CAI weight")
    plt.xticks(rotation=90)
    ax.yaxis.set_major_locator(
        MaxNLocator(5)
    )  # Automatically sets around 5 ticks on the y-axis

    # Custom legend
    handles, labels = ax.get_legend_handles_labels()
    assert labels[0] == source1 and labels[1] == source2
    new_labels = [
        f"{capitalize_first_word(source1)} (ENC = {enc1:.4g})",
        f"{capitalize_first_word(source2)} (ENC = {enc2:.4g})",
    ]
    for idx, label in enumerate(new_labels):
        if "protein family" in label:
            new_labels[idx] = label.replace("protein family ", "protein family\n")
    ax.legend(
        handles=handles,
        labels=new_labels,
        title="",
        loc="lower left",
        bbox_to_anchor=(-0.005, 0.005),
        frameon=False,
    )

    ax.set_xticks(desired_order)
    ax.set_xlim(
        0.5, 61.5
    )  # Add some space before the first codon and after the last codon

    if sort_by == "both":
        # Add annotations within the specified ranges
        ax.plot(
            [1, 61],
            [1, 1],
            color=colorblind_palette_10[4],
            linestyle=":",
            linewidth=1,
            alpha=0.6,
        )
        ax.text(60.5, 0.87, "Least biased (ENC = 61)", horizontalalignment="right")

        ax.plot(
            [1, 20],
            [1, 1],
            color=colorblind_palette_10[7],
            linestyle="--",
            linewidth=1,
            alpha=0.6,
        )

        ax.plot(
            [20, 21],
            [1, 0],
            color=colorblind_palette_10[7],
            linestyle="--",
            linewidth=1,
            alpha=0.6,
        )  # Vertical line indicating transition
        ax.plot(
            [21, 61],
            [0, 0],
            color=colorblind_palette_10[7],
            linestyle="--",
            linewidth=1,
            alpha=0.6,
        )
        ax.text(21.5, 0.05, "Most biased (ENC = 20)", horizontalalignment="left")

    sns.despine()

    scale_left_right = 0.129  # Larger --> wider
    scale_top_bottom = 0.255  # Larger --> shorter
    plt.subplots_adjust(
        left=(1 - scale_left_right) * fig.subplotpars.left,
        right=(1 + scale_left_right) * fig.subplotpars.right,
        top=(1 - scale_top_bottom) * fig.subplotpars.top,
        bottom=(1 + scale_top_bottom) * fig.subplotpars.bottom,
    )
    plt.show()

    if dir_path is not None:
        if "protein family" in source1:
            source1 = "protein_family"
        if "protein family" in source2:
            source2 = "protein_family"
        if "antibodies" in source1:
            source1 = "antibodies"
        if "antibodies" in source2:
            source2 = "antibodies"
        if "germline" in source1:
            source1 = "germline"
        if "germline" in source2:
            source2 = "germline"
        fig_name = f"{source1}_vs_{source2}"
        if additional_fig_name is not None:
            fig_name += f"_{additional_fig_name}"
        save_figure(fig, dir_path, fig_name)

    return fig


def plot_clustering(
    df_data_units: pd.Series,
    variable: str,
    criteria: str,
    labels: pd.Series,  # Corresponding labels for each frequency in df_data_units
    source_type: str,
    dir_path: str | Path | None = None,
    standardize: bool = False,
    cluster_type: str = "umap",
    n_dimensions: int = 2,
    random_state: int = 42,
) -> None:
    if cluster_type != "umap" or n_dimensions != 2:
        raise ValueError("Only 2D UMAP clustering is supported.")

    if dir_path is not None:
        dir_path = Path(dir_path)

    # Flatten each DataFrame and create a single DataFrame with relevant labels
    flattened_data = [
        data_unit[variable].values.flatten() for data_unit in df_data_units
    ]

    if len(flattened_data) != len(labels):
        raise ValueError("The number of data units and labels must match.")

    df_clustering = pd.DataFrame(flattened_data)
    df_clustering["labels"] = labels.to_numpy()  # Add labels as a column

    # Separate features (codon frequencies of data units) and labels
    X = df_clustering.drop("labels", axis=1)

    if standardize:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = X

    dim1 = "UMAP_1"
    dim2 = "UMAP_2"

    # Apply UMAP
    dim_reduction = umap.UMAP(n_components=n_dimensions, random_state=random_state)
    X_dim_reduction = dim_reduction.fit_transform(X_scaled)

    xlabel = "UMAP dimension 1"
    ylabel = "UMAP dimension 2"

    # Apply DBSCAN clustering with tuned parameters
    # Set the DBSCAN parameters
    eps_values = {
        "frequency": 0.3,
        "frequency_in_aa": 0.3,
        "frequency_in_aa_normalized_by_max": 0.9,
    }

    if criteria == "disease":
        eps_values["frequency_in_aa_normalized_by_max"] = 0.9
    elif criteria == "vaccine":
        eps_values["frequency_in_aa_normalized_by_max"] = 0.6
    else:
        raise ValueError(f"Unsupported criteria: {criteria}")

    dbscan = DBSCAN(eps=eps_values[variable], min_samples=5)
    clusters = dbscan.fit_predict(X_dim_reduction)

    # Add cluster information to the DataFrame
    df_clustering["cluster"] = clusters

    num_labels = df_clustering["labels"].nunique()

    # Remove noise (cluster -1) before computing metrics
    mask = clusters != -1  # Exclude noise points (cluster -1)
    X_dim_reduction_no_noise = X_dim_reduction[mask]  # Filter out noise points
    clusters_no_noise = clusters[mask]  # Filter out noise points from clusters
    if len(clusters_no_noise) == 0:
        is_only_noise_cluster = True
    else:
        is_only_noise_cluster = False

    # Calculate Silhouette Score and Davies-Bouldin Index (without noise)
    if len(set(clusters_no_noise)) > 1:  # Ensure there is more than one cluster
        sil_score = silhouette_score(X_dim_reduction_no_noise, clusters_no_noise)
        db_index = davies_bouldin_score(X_dim_reduction_no_noise, clusters_no_noise)
    else:
        sil_score = None
        db_index = None

    # Plotting 2D UMAP visualizations
    df_clustering[dim1] = X_dim_reduction[:, 0]
    df_clustering[dim2] = X_dim_reduction[:, 1]

    # Scatter Plot with True Labels
    fig_width = FIG_FULL_WIDTH / 2 - MATPLOTLIB_PAD_INCHES
    fig_height = FIG_MAX_HEIGHT / 2 - MATPLOTLIB_PAD_INCHES
    fig_dim_reduction = plt.figure(figsize=(fig_width, fig_height))
    sns.scatterplot(
        x=dim1,
        y=dim2,
        hue="labels",
        style="labels",
        palette=sns.color_palette("hsv", n_colors=num_labels),
        data=df_clustering,
        legend="full",
        s=10,
        alpha=0.7,
    )
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    plt.show()

    if dir_path is not None:
        save_figure(
            fig_dim_reduction,
            dir_path,
            fig_name=f"dim_reduction={cluster_type}_{n_dimensions}d_{source_type}_criteria={criteria}_variable={variable}_all_labels",
        )

    # Visualize DBSCAN clusters
    fig_dbscan = plt.figure(figsize=(fig_width, fig_height))
    sns.scatterplot(
        x=dim1,
        y=dim2,
        hue="cluster",
        palette="tab10",
        data=df_clustering,
        legend="full",
        s=10,
        alpha=0.7,
    )

    # Display silhouette and Davies-Bouldin scores calculated without noise points
    if sil_score is not None and db_index is not None:
        xy_pos1 = (0.04, 0.1)
        xy_pos2 = (xy_pos1[0], xy_pos1[1] - 0.05)
        plt.annotate(
            f"Silhouette score = {format_float(sil_score, '.4f')}",
            xy=xy_pos1,
            xycoords="axes fraction",
        )
        plt.annotate(
            f"Davies-Bouldin index = {format_float(db_index, '.4f')}",
            xy=xy_pos2,
            xycoords="axes fraction",
        )

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend(title="Cluster")
    plt.show()

    if dir_path is not None:
        save_figure(
            fig_dbscan,
            dir_path,
            fig_name=f"dbscan_dim_reduction={cluster_type}_{n_dimensions}d_{source_type}_criteria={criteria}_variable={variable}",
        )

    if is_only_noise_cluster:
        print("Exiting due to only a noise cluster")
        return

    # Hypergeometric test for each unique label in each cluster (excluding noise cluster -1)
    labels_names = np.unique(df_clustering["labels"])
    results = []

    for label in labels_names:
        for cluster in np.unique(df_clustering["cluster"]):
            # Skip if cluster is -1 (noise in DBSCAN)
            if cluster == -1:
                continue

            # Observed number of labels in this cluster
            k = len(
                df_clustering[
                    (df_clustering["labels"] == label)
                    & (df_clustering["cluster"] == cluster)
                ]
            )

            # Total number of labels of this type
            K = len(df_clustering[df_clustering["labels"] == label])

            # Total number of labels in the cluster
            n = len(df_clustering[df_clustering["cluster"] == cluster])

            # Total number of labels (population size)
            N = len(df_clustering)

            # Perform hypergeometric test (P(X >= k))
            if (
                n > 0 and K > 0
            ):  # Only perform the test if there are labels in the subset and cluster
                p_value = hypergeom.sf(k - 1, N, K, n)
            else:
                p_value = 1.0  # If no label of this type exists in the cluster, p-value is 1 (no enrichment)

            # Save results
            results.append(
                {
                    "label": label,
                    "cluster": cluster,
                    "observed_count": k,
                    "expected_count": (K / N)
                    * n,  # Expected number of labels in the cluster
                    "p_value": p_value,
                }
            )

    # Convert results to DataFrame and display
    results_df = pd.DataFrame(results)
    print(results_df)

    # Format the p_value column
    results_df["p_value_formatted"] = results_df["p_value"].map(lambda p: f"{p:.3g}")
    # Create a pivot table summarizing the observed count for each label in each cluster
    pivot_table1 = results_df.pivot_table(
        index="label", columns="cluster", values="observed_count", aggfunc="sum"
    )
    print(pivot_table1)
    pivot_table2 = results_df.pivot_table(
        index="label", columns="cluster", values="p_value_formatted", aggfunc="sum"
    )
    print(pivot_table2)

    # Convert the pivot table to long format for easy plotting
    melted_counts = pivot_table1.reset_index().melt(
        id_vars="label", var_name="cluster", value_name="observed_count"
    )

    # Specify the order of clusters
    cluster_order = sorted(melted_counts["cluster"].unique())

    # Create a FacetGrid with custom figure size
    if criteria == "disease":
        fig_width = FIG_FULL_WIDTH - MATPLOTLIB_PAD_INCHES
        fig_height = FIG_MAX_HEIGHT - MATPLOTLIB_PAD_INCHES
    elif criteria == "vaccine":
        fig_width = FIG_FULL_WIDTH * 3 / 5 - MATPLOTLIB_PAD_INCHES
        fig_height = FIG_MAX_HEIGHT * 3 / 5 - MATPLOTLIB_PAD_INCHES
    else:
        raise ValueError

    # Get the actual number of unique labels
    total_labels = results_df["label"].nunique()
    col_wrap = 5

    # Calculate the number of rows needed for the actual data
    num_rows = (total_labels // col_wrap) + (total_labels % col_wrap > 0)
    # Calculate total counts for each label
    total_counts = results_df.groupby("label")["observed_count"].sum()

    # Function to annotate p-values on each bar
    def annotate_bars(ax, label, p_value_star_format):
        for patch in ax.patches:
            if (
                patch.get_height() > 0
            ):  # Only annotate if the bar's height is greater than 0
                cluster = int(patch.get_x() + patch.get_width() / 2)
                p_value = results_df[
                    (results_df["label"] == label) & (results_df["cluster"] == cluster)
                ]["p_value"].values[0]
                if p_value_star_format:
                    rotation = 0
                else:
                    rotation = 90
                ax.annotate(
                    format_p_value(p_value, star_format=p_value_star_format),
                    (
                        patch.get_x() + patch.get_width() / 2,
                        patch.get_height() / ax.get_ylim()[1] + 0.02,
                    ),
                    ha="center",
                    va="bottom",
                    rotation=rotation,
                    xycoords=("data", "axes fraction"),
                )

    for p_value_star_format in [False, True]:
        g = sns.FacetGrid(
            melted_counts,
            col="label",
            col_wrap=col_wrap,
            height=fig_height / num_rows,
            aspect=fig_width / fig_height,
            sharex=True,
            sharey=False,
        )

        # Map the barplot to the grid
        g.map(sns.barplot, "cluster", "observed_count", order=cluster_order)

        # Use the FacetGrid's axes and col_names attributes to annotate each subplot
        for ax, label in zip(g.axes.flatten(), g.col_names):
            annotate_bars(ax, label, p_value_star_format)

        # Adjust to move titles below x-tick labels and add counts to titles
        for ax, label in zip(g.axes.flatten(), g.col_names):
            ax.set_title("")  # Remove the default title
            # Get the total count for the current label
            count = total_counts[label]
            if p_value_star_format:
                y_pos = -0.3
            else:
                y_pos = -0.45
            ax.text(
                0.5,
                y_pos,
                f"{label} (n = {int(count)})",
                ha="center",
                va="top",
                transform=ax.transAxes,
            )

        # Show x-tick labels on all subplots and use integer y-axis ticks
        for ax in g.axes.flatten():
            ax.tick_params(axis="x", which="both", labelbottom=True)
            ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))

        # Suppress individual axis labels, as we'll add global labels below
        g.set_axis_labels("", "")

        # Add shared x and y labels for the entire figure using figtext
        plt.figtext(0.5, -0.005, "Cluster", ha="center", va="center")
        plt.figtext(
            0.02,
            0.5,
            "Enrichment (counts)",
            ha="center",
            va="center",
            rotation="vertical",
        )

        # Adjust subplot spacing (adds space between the subplots)
        if p_value_star_format:
            hspace = 0.6
        else:
            hspace = 1.8
        plt.subplots_adjust(hspace=hspace)

        plt.show()

        if dir_path is not None:
            save_figure(
                g,
                dir_path,
                fig_name=f"enrichment_dim_reduction={cluster_type}_grid_{n_dimensions}d_{source_type}_criteria={criteria}_variable={variable}_p_value_star_format={p_value_star_format}",
            )

    # Filter out rows with zero counts, as they don't need to be plotted
    melted_df = melted_counts[melted_counts["observed_count"] > 0].copy()

    # Group by cluster and label
    grouped_df = melted_df.groupby(["cluster", "label"]).sum().reset_index()

    # Sort by cluster and label
    grouped_df = grouped_df.sort_values(by=["cluster", "label"])

    # Set up the plot size and create the figure
    fig_width = FIG_FULL_WIDTH - MATPLOTLIB_PAD_INCHES
    fig_height = FIG_MAX_HEIGHT / 3
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    # Create the bar plot with labels as x-ticks, grouped by clusters
    sns.barplot(
        x="label",
        y="observed_count",
        hue="cluster",
        data=grouped_df,
        dodge=True,
        ax=ax,
    )

    # Customize the x-tick labels and rotate them for readability
    plt.xticks(rotation=90, ha="center")

    # Annotate clusters below the x-ticks
    unique_clusters = grouped_df["cluster"].unique()
    for cluster in unique_clusters:
        cluster_df = grouped_df[grouped_df["cluster"] == cluster]
        label_positions = cluster_df.index.tolist()
        mid_position = np.mean(label_positions)
        ax.annotate(
            cluster,
            xy=(mid_position, -0.15),
            xycoords=("data", "axes fraction"),
            ha="center",
            va="top",
            annotation_clip=False,
        )

    # Customize x-axis and y-axis labels
    plt.xlabel("Label")
    plt.ylabel("Enrichment (counts)")

    # Customize y-axis ticks
    ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))

    sns.despine()

    # Add shared title and spacing adjustments
    plt.title("Cluster Enrichment by Label")
    plt.tight_layout()

    if dir_path is not None:
        fig_name = f"enrichment_cluster_label_plot_{cluster_type}_{n_dimensions}d_{source_type}_criteria={criteria}_variable={variable}"
        save_figure(fig, dir_path, fig_name)

    plt.show()

    # Enable inline display of the Bokeh figure in Jupyter
    output_notebook()

    # Define 96 pixels per inch
    ppi = 96

    # Desired figure size in inches
    if criteria == "disease":
        fig_width = FIG_FULL_WIDTH * 2 / 3 - MATPLOTLIB_PAD_INCHES
        fig_height = FIG_MAX_HEIGHT / 2 - MATPLOTLIB_PAD_INCHES
        font_size = 5.5
    elif criteria == "vaccine":
        fig_width = FIG_FULL_WIDTH * 4 / 9 - MATPLOTLIB_PAD_INCHES
        fig_height = FIG_MAX_HEIGHT / 3 - MATPLOTLIB_PAD_INCHES
        font_size = 4.5
    else:
        raise ValueError

    # Convert inches to pixels
    fig_width_px = int(fig_width * ppi)
    fig_height_px = int(fig_height * ppi)

    pad_pixels = int(MATPLOTLIB_PAD_INCHES * ppi)

    # Filter out rows with zero counts, as they don't need to be plotted
    melted_df = melted_counts[melted_counts["observed_count"] > 0].copy()

    # Convert cluster values to strings for Bokeh compatibility
    melted_df["cluster"] = melted_df["cluster"].astype(str)

    # Prepare the factors (the combinations of clusters and labels) for Bokeh
    factors = [
        (str(cluster), label)
        for cluster, label in zip(melted_df["cluster"], melted_df["label"])
    ]

    source = ColumnDataSource(
        data={
            "x": factors,
            "counts": melted_df["observed_count"],
            "labels": melted_df["observed_count"],
        }
    )

    # Create the figure with Arial font and the specified size in pixels
    p = figure(
        x_range=FactorRange(*factors),
        height=fig_height_px,
        width=fig_width_px,
        toolbar_location=None,
        tools="",
    )

    # Add a vertical bar glyph, with a single color for all bars
    p.vbar(
        x="x",
        top="counts",
        width=0.8,
        source=source,
        color="#1f77b4",
        line_color=None,
    )

    # Add labels (annotations) above each bar showing the exact count, centered properly
    labels = LabelSet(
        x="x",
        y="counts",
        text="labels",
        level="glyph",
        x_offset=0,
        y_offset=2,
        source=source,
        text_font_size=f"{font_size}pt",
        text_font=bokeh_value("Arial"),
        text_align="center",
    )
    labels.text_font_style = "normal"
    labels.text_color = "black"
    p.add_layout(labels)

    p.xaxis.axis_label = f"{capitalize_first_word(criteria)}s within clusters"
    p.yaxis.axis_label = "Count"

    p.y_range.start = 0

    # Remove grid lines and background lines
    p.xgrid.grid_line_color = None
    p.ygrid.grid_line_color = None
    p.outline_line_color = None

    p.axis.axis_line_color = None  # Removes all axes lines (top and right included)
    p.yaxis.axis_line_color = "black"  # Re-add left axis line
    p.xaxis.axis_line_color = "black"  # Re-add bottom axis line

    # Remove minor ticks from y-axis
    p.yaxis.minor_tick_line_color = None

    # Set fonts
    p.xaxis.axis_label_text_font_size = f"{font_size}pt"
    p.xaxis.axis_label_text_font = "Arial"
    p.xaxis.major_label_text_font_size = f"{font_size}pt"
    p.xaxis.major_label_text_font = "Arial"
    p.yaxis.axis_label_text_font_size = f"{font_size}pt"
    p.yaxis.axis_label_text_font = "Arial"
    p.yaxis.major_label_text_font_size = f"{font_size}pt"
    p.yaxis.major_label_text_font = "Arial"

    p.xaxis.major_tick_in = 0  # Set it such that the ticks will be only outside
    p.yaxis.major_tick_in = 0  # Set it such that the ticks will be only outside

    # Set tick length to 5 pixels to match Matplotlib's default
    p.xaxis.major_tick_out = 5
    p.yaxis.major_tick_out = 5

    # Rotate the x-axis labels by 90 degrees
    p.xaxis.major_label_orientation = 1.57  # 1.57 radians = 90 degrees

    # Hide categorical axis separators
    p.xaxis.separator_line_alpha = 0

    p.xaxis.group_text_font = "Arial"
    p.xaxis.group_text_font_size = f"{font_size}pt"
    p.xaxis.group_text_font_style = "normal"
    p.xaxis.group_text_color = "black"

    p.xaxis.subgroup_text_font = "Arial"
    p.xaxis.subgroup_text_font_size = f"{font_size}pt"
    p.xaxis.subgroup_text_font_style = "normal"
    p.xaxis.subgroup_text_color = "black"

    # Extend the y-axis range to give more space above the tallest bar
    p.y_range.end = (
        max(source.data["counts"]) * 1.1
    )  # Add 10% extra space above the tallest bar

    p.xaxis.axis_label_text_font_style = "normal"
    p.xaxis.major_label_text_font_style = "normal"
    p.yaxis.axis_label_text_font_style = "normal"
    p.yaxis.major_label_text_font_style = "normal"

    p.xaxis.axis_label_text_color = "black"
    p.xaxis.major_label_text_color = "black"
    p.yaxis.axis_label_text_color = "black"
    p.yaxis.major_label_text_color = "black"

    # Remove extra space (tight layout)
    p.min_border_left = pad_pixels
    p.min_border_right = pad_pixels
    p.min_border_top = pad_pixels
    p.min_border_bottom = pad_pixels

    show(p)

    if dir_path is not None:
        # Enable SVG output
        p.output_backend = "svg"

        print(
            f"Saving figure of requested size {fig_width:.3f}x{fig_height:.3f} inches to {dir_path}..."
        )

        fig_name = (
            f"enrichment_groupedby_clusters_dim_reduction={cluster_type}_grid_"
            f"{n_dimensions}d_{source_type}_criteria={criteria}_variable={variable}"
        )

        fig_path = dir_path / fig_name
        fig_path.parent.mkdir(exist_ok=True, parents=True)

        # Export the plot as PNG
        fig_path_png = f"{fig_path}.png"
        export_png(p, filename=fig_path_png)
        check_saved_figure_size(fig_path_png, dpi=ppi)

        # Export the plot as SVG
        fig_path_svg = f"{fig_path}.svg"
        export_svg(p, filename=fig_path_svg)

        # Convert the SVG to PDF
        fig_path_pdf = f"{fig_path}.pdf"
        cairosvg.svg2pdf(url=fig_path_svg, write_to=fig_path_pdf)

    # Desired figure size in inches
    fig_width = FIG_FULL_WIDTH / 3 - MATPLOTLIB_PAD_INCHES
    fig_height = FIG_MAX_HEIGHT * 2 / 3 - MATPLOTLIB_PAD_INCHES

    # Convert inches to pixels
    fig_width_px = int(fig_width * ppi)
    fig_height_px = int(fig_height * ppi)

    pad_pixels = MATPLOTLIB_PAD_INCHES * ppi

    # Filter out rows with zero counts, as they don't need to be plotted
    melted_df = melted_counts[melted_counts["observed_count"] > 0].copy()

    # Prepare the unique labels and clusters for the Sankey diagram
    unique_labels = melted_df["label"].unique().tolist()
    unique_clusters = melted_df["cluster"].unique().tolist()

    # Combine the labels and clusters for Sankey
    all_nodes = unique_labels + unique_clusters

    # Create the source and target mappings
    source = [all_nodes.index(label) for label in melted_df["label"]]
    target = [all_nodes.index(cluster) for cluster in melted_df["cluster"]]

    # The values represent the observed counts from the melted_df
    values = melted_df["observed_count"].tolist()

    # Compute the dynamic counts for each label
    label_counts = [
        np.sum(melted_df[melted_df["label"] == label]["observed_count"])
        for label in unique_labels
    ]

    # Update label names to include counts dynamically
    labels_with_counts = [
        f"{label} (n = {label_counts[i]})" for i, label in enumerate(unique_labels)
    ] + unique_clusters

    fig = go.Figure(
        go.Sankey(
            node={
                "pad": 15,
                "thickness": 20,
                "line": {"color": "black", "width": 0.5},
                "label": labels_with_counts,
                "color": "SteelBlue",
            },
            link={
                "source": source,
                "target": target,
                "value": values,
                "color": "rgba(173, 216, 230, 0.65)",  # Lightblue with opacity
            },
        )
    )

    # Update layout to set the global font to Arial and size 6, and set figure size to the calculated pixels
    fig.update_layout(
        font={
            "size": 6,
            "family": "Arial",
            "color": "black",
        },  # Set font to Arial size 6 globally
        width=fig_width_px,  # Converted width from inches to pixels
        height=fig_height_px,  # Converted height from inches to pixels
        margin={
            "l": pad_pixels + 0.1,
            "r": pad_pixels,
            "t": pad_pixels + 0.15 * ppi,
            "b": pad_pixels,
        },
    )

    # Add annotations for the left and right node columns
    fig.add_annotation(
        {
            "x": -0.015,
            "y": 1.03,
            "text": capitalize_first_word(criteria),
            "showarrow": False,
            "font": {"size": 6, "family": "Arial", "color": "black"},
        }
    )

    fig.add_annotation(
        {
            "x": 1.01,
            "y": 1.03,
            "text": "Cluster",
            "showarrow": False,
            "font": {"size": 6, "family": "Arial", "color": "black"},
        }
    )

    fig.show()

    if dir_path is not None:
        print(
            f"Saving figure of requested size {fig_width:.3f}x{fig_height:.3f} inches to {dir_path}..."
        )

        fig_name = (
            "sankey_diagram_enrichment_groupedby_clusters_"
            f"dim_reduction={cluster_type}_grid_{n_dimensions}d_{source_type}_"
            f"criteria={criteria}_variable={variable}"
        )

        fig_path = dir_path / fig_name
        fig_path.parent.mkdir(exist_ok=True, parents=True)

        # Export the plot as PNG
        fig_path_png = f"{fig_path}.png"
        fig.write_image(fig_path_png)
        check_saved_figure_size(fig_path_png, dpi=ppi)

        # Export the plot as SVG
        fig_path_svg = f"{fig_path}.svg"
        fig.write_image(fig_path_svg)

        # Export the plot as PDF
        fig_path_pdf = f"{fig_path}.pdf"
        fig.write_image(fig_path_pdf)

    # FacetGrid for each label
    # Custom function to highlight points
    def highlight_points(data, label, ax, **kwargs):
        if criteria == "disease":
            s_size = 6
        elif criteria == "vaccine":
            s_size = 20
        else:
            raise ValueError
        ax.scatter(
            data.loc[data["labels"] != label, dim1],
            data.loc[data["labels"] != label, dim2],
            alpha=0.3,
            s=s_size,
            color=colorbrewer_rdylbu_2[1],
            marker="o",
            edgecolors="none",
            label=f"Other {criteria}s",
        )
        ax.scatter(
            data.loc[data["labels"] == label, dim1],
            data.loc[data["labels"] == label, dim2],
            alpha=0.7,
            s=s_size,
            color=colorbrewer_rdylbu_2[0],
            marker="^",
            edgecolors="none",
            label=f"Selected {criteria}",
        )

    # Setup figure and gridspec layout
    ncols = 4
    nrows = (num_labels + ncols - 1) // ncols

    fig_width = FIG_FULL_WIDTH - MATPLOTLIB_PAD_INCHES
    if criteria == "disease":
        fig_height = FIG_MAX_HEIGHT - MATPLOTLIB_PAD_INCHES
    elif criteria == "vaccine":
        fig_height = FIG_MAX_HEIGHT / 2 - MATPLOTLIB_PAD_INCHES
    else:
        raise ValueError
    fig_dim_reduction_grid = plt.figure(figsize=(fig_width, fig_height))
    gs = gridspec.GridSpec(nrows, ncols)

    # Calculate the total number of points directly
    total_n = df_clustering.shape[0]  # Total number of rows in the dataframe

    # Print the total number of points across all labels
    print(f"Total number of points (n = {total_n})")

    # Loop over labels and plot each one in the correct subplot
    for i, label in enumerate(df_clustering["labels"].unique()):
        if i == 0:
            ax = fig_dim_reduction_grid.add_subplot(gs[i])  # First subplot
        else:
            ax = fig_dim_reduction_grid.add_subplot(
                gs[i],
                sharex=fig_dim_reduction_grid.axes[0],
                sharey=fig_dim_reduction_grid.axes[0],
            )  # Share x and y axes

        highlight_points(df_clustering, label, ax=ax)

        # Calculate the number of labels in this facet and include it in the title
        subset = df_clustering[df_clustering["labels"] == label]
        num_points = subset.shape[0]
        ax.set_title(f"{label} (n = {num_points})")  # Set title with count of points

        # Remove both ticks and labels for subplots not in the last row and not in the first column
        if i // ncols != nrows - 1:  # Not in the last row
            ax.set_xlabel("")
            ax.tick_params(
                labelbottom=False, bottom=False
            )  # Hide x-axis ticks and labels
        if i % ncols != 0:  # Not in the first column
            ax.set_ylabel("")
            ax.tick_params(labelleft=False, left=False)  # Hide y-axis ticks and labels

    # Manually set the ticks on the first axis
    fig_dim_reduction_grid.axes[0].xaxis.set_major_locator(
        MaxNLocator(5)
    )  # Automatically sets around 5 ticks on the x-axis
    fig_dim_reduction_grid.axes[0].yaxis.set_major_locator(
        MaxNLocator(5)
    )  # Automatically sets around 5 ticks on the y-axis

    # Add central labels
    # New group axes
    ax_group = fig_dim_reduction_grid.add_subplot(gs[:, :])
    ax_group.set_xticks([])
    ax_group.set_yticks([])
    ax_group.set_frame_on(False)
    if criteria == "disease":
        label_pad = 20
    elif criteria == "vaccine":
        label_pad = 30
    else:
        raise ValueError
    ax_group.set_xlabel(xlabel, labelpad=label_pad)
    ax_group.set_ylabel(ylabel, labelpad=20)

    # Display the legend globally (using the last created legend object with increased marker size)
    handles, labels = ax.get_legend_handles_labels()
    # Reverse the order of handles and labels
    handles.reverse()
    labels.reverse()
    if criteria == "disease":
        y_pos = -0.105
    elif criteria == "vaccine":
        y_pos = -0.145
    else:
        raise ValueError
    ax_group.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, y_pos),
        ncol=2,
        frameon=False,
        markerscale=2,
    )

    sns.despine()
    plt.subplots_adjust(wspace=0.06, hspace=0.2)

    scale_left_right = 0.15  # Larger --> wider
    scale_top_bottom = -0.11  # Larger --> shorter
    plt.subplots_adjust(
        left=(1 - scale_left_right) * fig_dim_reduction_grid.subplotpars.left,
        right=(1 + scale_left_right) * fig_dim_reduction_grid.subplotpars.right,
        top=(1 - scale_top_bottom) * fig_dim_reduction_grid.subplotpars.top,
        bottom=(1 + scale_top_bottom) * fig_dim_reduction_grid.subplotpars.bottom,
    )

    plt.show()

    if dir_path is not None:
        save_figure(
            fig_dim_reduction_grid,
            dir_path,
            fig_name=f"dim_reduction={cluster_type}_grid_{n_dimensions}d_{source_type}_criteria={criteria}_variable={variable}",
        )


def plot_hierarchically_clustering(
    data_sources_dfs: list[pd.DataFrame],
    variable: str,
    sources_labels: list[
        str
    ],  # Corresponding labels (names) for each source in data_sources_dfs
    source_type: str,
    figure_size: tuple[int, int] | list[int],
    dendrogram_ratio: tuple[float, float] | list[float],
    dir_path: str | None = None,
) -> None:
    # Combine the data from all DataFrames
    df_combined_data = pd.concat([df[variable] for df in data_sources_dfs], axis=1)
    df_combined_data.columns = sources_labels
    df_combined_data.index = data_sources_dfs[0][source_type]

    # Create a clustered heatmap of sources
    fig_clustering = sns.clustermap(
        df_combined_data,
        method="complete",
        cmap="viridis",
        annot=True,
        fmt=".5f",
        figsize=figure_size,
        yticklabels=True,
        dendrogram_ratio=dendrogram_ratio,
        cbar_pos=(1.02, 0.4, 0.03, 0.2),
    )

    print(
        f"Hierarchically-clustered heatmap: {source_type} comparison across sources\nCriteria: {variable}"
    )
    plt.show()

    if dir_path is not None:
        fig_name = f"{source_type}_criteria={variable}"
        save_figure(fig_clustering, dir_path, fig_name)


def plot_heatmap_ordered(
    data_sources_dfs: list[pd.DataFrame],
    variable: str,
    sources_labels: list[
        str
    ],  # Corresponding labels (names) for each source in data_sources_dfs
    source_type: str,  # "aa" or "codon"
    criteria: str,  # Label for the x-axis
    dir_path: str | None = None,
) -> None:
    if source_type not in ["aa", "codon"]:
        raise ValueError("source_type must be either 'aa' or 'codon'")

    # Combine the data from all DataFrames
    combined_data = []
    for df in data_sources_dfs:
        if source_type == "codon":
            # Ensure the DataFrame is sorted by 'aa' and 'codon'
            df_sorted = df.sort_values(by=["aa", "codon"])
            combined_data.append(df_sorted.set_index(["aa", "codon"])[variable])
        else:
            # Ensure the DataFrame is sorted by 'aa'
            df_sorted = df.sort_values(by=["aa"])
            combined_data.append(df_sorted.set_index("aa")[variable])

    df_combined_data = pd.concat(combined_data, axis=1)
    df_combined_data.columns = sources_labels

    if source_type == "codon":
        # Manually add spaces between amino acid groups
        spaced_data = []
        codon_labels = []
        previous_aa = None
        for (aa, codon), row in df_combined_data.iterrows():
            if aa != previous_aa and previous_aa is not None:
                # Add a NaN row for spacing and a corresponding empty label
                spaced_data.append(
                    pd.Series(
                        [np.nan] * len(sources_labels),
                        index=sources_labels,
                        name=(np.nan, np.nan),
                    )
                )
                codon_labels.append("")
            spaced_data.append(row)
            codon_labels.append(codon)
            previous_aa = aa

        df_spaced_data = pd.DataFrame(spaced_data)

        # Adjust the figure size to accommodate the "Codon" label and amino acid labels
        if criteria == "region":
            fig_width = FIG_FULL_WIDTH / 3 - MATPLOTLIB_PAD_INCHES
        else:
            fig_width = FIG_FULL_WIDTH * 2 / 3 - MATPLOTLIB_PAD_INCHES
        fig_height = FIG_MAX_HEIGHT - MATPLOTLIB_PAD_INCHES
        fig_clustering = plt.figure(figsize=(fig_width, fig_height))

        if variable == "frequency":
            label = "Frequency"
        elif variable == "frequency_in_aa":
            label = "Frequency within amino acid"
        elif variable == "frequency_in_aa_normalized_by_max":
            label = "CAI weight"
        else:
            raise ValueError

        ax = sns.heatmap(
            df_spaced_data,
            cmap="viridis",
            annot=False,
            fmt=".5f",
            cbar_kws={
                "label": label,
                "location": "top",
                "anchor": (0.5, -0.25),
                "aspect": 30,
            },
        )

        # Set the codon labels
        ax.set_yticks(np.arange(len(codon_labels)) + 0.5)
        ax.set_yticklabels(codon_labels)

        # Set the xlabel and ylabel
        ylabel = "Codon"
        plt.ylabel(ylabel, labelpad=21)  # Move the ylabel to the left

        # Adding amino acid annotations to the left of the codon labels
        prev_aa = ""
        aa_mid_positions = {}
        for i, (aa, codon) in enumerate(df_spaced_data.index):
            if aa != prev_aa and not pd.isna(aa):
                aa_mid_positions[aa] = []
            if not pd.isna(aa):
                aa_mid_positions[aa].append(i)
            prev_aa = aa

        if criteria == "region":
            x_pos = -0.13
            plt.xlabel(capitalize_first_word(criteria), labelpad=5)
        else:
            x_pos = -0.064
            plt.xticks(rotation=90)
            plt.xlabel(capitalize_first_word(criteria), labelpad=8)

        aa_transform = blended_transform_factory(ax.transAxes, ax.transData)

        for aa, positions in aa_mid_positions.items():
            if not pd.isna(aa):
                mid_pos = np.mean(positions) + 0.5
                ax.annotate(
                    aa,
                    xy=(x_pos, mid_pos),
                    xycoords=aa_transform,
                    ha="right",
                    va="center",
                    color="black",
                    annotation_clip=False,
                )

        # Remove ticks for rows that are only used as empty rows for space
        yticks = ax.yaxis.get_major_ticks()
        for i, label in enumerate(df_spaced_data.index):
            if pd.isna(label[0]):
                yticks[i].set_visible(False)

    else:
        # Adjust the figure size for amino acid frequencies
        if criteria == "region":
            fig_width = FIG_FULL_WIDTH / 3 - MATPLOTLIB_PAD_INCHES
        else:
            fig_width = FIG_FULL_WIDTH * 2 / 3 - MATPLOTLIB_PAD_INCHES
        fig_height = FIG_MAX_HEIGHT / 3 - MATPLOTLIB_PAD_INCHES
        fig_clustering = plt.figure(figsize=(fig_width, fig_height))
        ax = sns.heatmap(
            df_combined_data,
            cmap="viridis",
            annot=False,
            fmt=".5f",
            cbar_kws={
                "label": "Frequency",
                "location": "top",
                "anchor": (0.5, -0.25),
                "aspect": 30,
            },
        )

        # Set the amino acid labels
        ax.set_yticks(np.arange(len(df_combined_data.index)) + 0.5)
        ax.set_yticklabels(df_combined_data.index, rotation=0)

        # Set the xlabel and ylabel
        ylabel = "Amino acid"
        plt.xlabel(capitalize_first_word(criteria))
        plt.ylabel(ylabel)

    print(
        f"Heatmap: {source_type} comparison across {criteria} sources\nCriteria: {variable}"
    )

    scale_left_right = 0.4  # Larger --> wider
    scale_top_bottom = -0.5  # Larger --> shorter
    plt.subplots_adjust(
        left=(1 - scale_left_right) * fig_clustering.subplotpars.left,
        right=(1 + scale_left_right) * fig_clustering.subplotpars.right,
        top=(1 - scale_top_bottom) * fig_clustering.subplotpars.top,
        bottom=(1 + scale_top_bottom) * fig_clustering.subplotpars.bottom,
    )

    plt.show()

    if dir_path is not None:
        fig_name = f"{source_type}_criteria={variable}_sources={criteria}"
        save_figure(fig_clustering, dir_path, fig_name)


def plot_hierarchically_clustering_using_distances(
    data_sources_dfs: list[pd.DataFrame],
    variable: str,
    criteria: str,
    sources_labels: list[
        str
    ],  # Corresponding labels (names) for each source in data_sources_dfs
    source_type: str,
    distance_types: list[str],
    distance_labels: list[str],
    dendrogram_ratio: tuple[float, float] | list[float],
    dir_path: str | None = None,
) -> None:
    # Combine the data from all DataFrames
    df_combined_data = pd.concat([df[variable] for df in data_sources_dfs], axis=1)
    sources_labels = [label.replace("_antibodies", "") for label in sources_labels]
    df_combined_data.columns = sources_labels

    for distance_type, distance_label in zip(distance_types, distance_labels):
        # Compute distance or correlation distance matrix of all sources
        if distance_type in ["euclidean", "manhattan", "kl", "jsd"]:
            # Distance matrix
            distance_or_correlation_matrix = pdist(
                df_combined_data.transpose(),
                metric=lambda x, y, distance_type=distance_type: utils.compute_distance(
                    x=x, y=y, criteria=None, distance_type=distance_type
                ),
            )

            # Check if the matrix contains non-finite values
            # KL divergence may be non-finite when probabilities are zero
            if not np.isfinite(distance_or_correlation_matrix).all():
                warning_message = f"Non-finite values found in the distance/correlation matrix (using type of '{distance_type}')."
                warnings.warn(warning_message, RuntimeWarning)
                print(warning_message)
                continue

            # Convert the condensed distance matrix to a square matrix
            distance_or_correlation_matrix = squareform(distance_or_correlation_matrix)

            # Create a DataFrame with column and index names
            distance_or_correlation_matrix = pd.DataFrame(
                distance_or_correlation_matrix,
                columns=df_combined_data.columns,
                index=df_combined_data.columns,
            )
        elif distance_type in ["pearson", "spearman"]:
            # Correlation matrix
            distance_or_correlation_matrix = df_combined_data.corr(
                method=lambda x, y, distance_type=distance_type: utils.compute_distance(
                    x=x, y=y, criteria=None, distance_type=distance_type
                )
            )
        else:
            raise ValueError

        if criteria == "disease":
            colorbar_pos = (0.7, 0.12, 0.02, 0.3)
        elif criteria == "vaccine":
            colorbar_pos = (0.8, 0.05, 0.03, 0.2)
        else:
            colorbar_pos = (0.75, 0.1, 0.03, 0.2)

        fig_width = FIG_FULL_WIDTH / 2 - MATPLOTLIB_PAD_INCHES
        fig_height = FIG_MAX_HEIGHT / 2 - MATPLOTLIB_PAD_INCHES

        # Create a clustered correlation/distance heatmap of sources
        fig_clustering = sns.clustermap(
            distance_or_correlation_matrix,
            method="complete",
            cmap="Blues",
            annot=False,
            figsize=(fig_width, fig_height),
            yticklabels=True,
            dendrogram_ratio=dendrogram_ratio,
            row_cluster=True,
            col_cluster=True,
            cbar_kws={
                "label": f"{distance_label} {get_distance_or_correlation(distance_type)}"
            },
            cbar_pos=colorbar_pos,
        )

        fig_clustering.ax_heatmap.set_xticklabels(
            fig_clustering.ax_heatmap.get_xticklabels(),
            rotation=90,
            ha="center",
            va="top",
        )

        fig_clustering.ax_heatmap.set_yticklabels(
            fig_clustering.ax_heatmap.get_yticklabels(),
            rotation=0,
            ha="left",
            va="center",
        )

        # Get the reordered indices
        reordered_indices = fig_clustering.dendrogram_row.reordered_ind

        # Reorder the data based on the clustering result
        ordered_data = distance_or_correlation_matrix.iloc[reordered_indices, :].iloc[
            :, reordered_indices
        ]

        # Create a mask for the upper triangle
        mask = np.triu(np.ones_like(ordered_data, dtype=bool), k=1)

        # Create a clustered correlation/distance heatmap of sources with the mask applied (use heatmap to avoid dendrogram lines)
        fig_clustering = plt.figure(figsize=(fig_width, fig_height))
        ax = sns.heatmap(
            ordered_data,
            mask=mask,
            cmap="Blues",
            annot=False,
            yticklabels=True,
            cbar_kws={
                "label": f"{distance_label} {get_distance_or_correlation(distance_type)}",
                "shrink": 0.6,
                "pad": -0.32,
                "anchor": (0.5, 0.96),
            },
        )

        ax.set_xticklabels(ax.get_xticklabels(), rotation=90, ha="center", va="top")
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, ha="right", va="center")

        scale_left_right = -0.25  # Larger --> wider
        scale_top_bottom = 0.11  # Larger --> shorter
        plt.subplots_adjust(
            left=(1 - scale_left_right) * fig_clustering.subplotpars.left,
            right=(1 + scale_left_right) * fig_clustering.subplotpars.right,
            top=(1 - scale_top_bottom) * fig_clustering.subplotpars.top,
            bottom=(1 + scale_top_bottom) * fig_clustering.subplotpars.bottom,
        )

        plt.show()

        if dir_path is not None:
            fig_name = f"heatmap_{source_type}_criteria={criteria}_variable={variable}_distance_type={distance_type}"
            save_figure(fig_clustering, dir_path, fig_name)


def plot_heatmap_using_distances(
    data_sources_dfs: list[pd.DataFrame],
    variable: str,
    criteria: str,
    sources_labels: list[
        str
    ],  # Corresponding labels (names) for each source in data_sources_dfs
    source_type: str,
    distance_types: list[str],
    distance_labels: list[str],
    figure_size: tuple[int, int] | list[int],
    dir_path: str | None = None,
) -> None:
    # Combine the data from all DataFrames
    df_combined_data = pd.concat([df[variable] for df in data_sources_dfs], axis=1)
    sources_labels = [label.replace("_antibodies", "") for label in sources_labels]
    df_combined_data.columns = sources_labels

    for distance_type, distance_label in zip(distance_types, distance_labels):
        # Compute distance or correlation distance matrix of all sources
        if distance_type in ["euclidean", "manhattan", "kl", "jsd"]:
            # Distance matrix
            distance_or_correlation_matrix = pdist(
                df_combined_data.transpose(),
                metric=lambda x, y, distance_type=distance_type: utils.compute_distance(
                    x=x, y=y, criteria=None, distance_type=distance_type
                ),
            )

            # Check if the matrix contains non-finite values
            # KL divergence may be non-finite when probabilities are zero
            if not np.isfinite(distance_or_correlation_matrix).all():
                warning_message = f"Non-finite values found in the distance/correlation matrix (using type of '{distance_type}')."
                warnings.warn(warning_message, RuntimeWarning)
                print(warning_message)
                continue

            # Convert the condensed distance matrix to a square matrix
            distance_or_correlation_matrix = squareform(distance_or_correlation_matrix)

            # Create a DataFrame with column and index names
            distance_or_correlation_matrix = pd.DataFrame(
                distance_or_correlation_matrix,
                columns=df_combined_data.columns,
                index=df_combined_data.columns,
            )
        elif distance_type in ["pearson", "spearman"]:
            # Correlation matrix
            distance_or_correlation_matrix = df_combined_data.corr(
                method=lambda x, y, distance_type=distance_type: utils.compute_distance(
                    x=x, y=y, criteria=None, distance_type=distance_type
                )
            )
        else:
            raise ValueError

        # Mask the upper triangle
        mask = np.triu(np.ones_like(distance_or_correlation_matrix, dtype=bool), k=1)

        # Create a clustered correlation/distance heatmap of sources
        fig_heatmap = plt.figure(figsize=figure_size)
        sns.heatmap(
            distance_or_correlation_matrix,
            mask=mask,
            cmap="Blues",
            annot=True,
            fmt=".2g",
            yticklabels=True,
            cbar_kws={"label": distance_label},
        )

        plt.show()

        if dir_path is not None:
            fig_name = f"heatmap_{source_type}_criteria={criteria}_variable={variable}_distance_type={distance_type}"
            save_figure(fig_heatmap, dir_path, fig_name)


def get_regions_pair_index(df: pd.DataFrame, region1: str, region2: str):
    """Returns the index of the row in the DataFrame where the regions_pair matches the given region1 and region2, irrespective of order.

    Args:
    df: The DataFrame containing the 'regions_pair' column.
    region1: The first region in the pair.
    region2: The second region in the pair.

    Returns:
        The index of the row where the regions_pair matches (region1, region2) or (region2, region1).

    Raises:
        ValueError: If no match is found or if multiple matches are found.
    """
    # Create a mask for both possible orders
    mask = (df["regions_pair"] == (region1, region2)) | (
        df["regions_pair"] == (region2, region1)
    )

    # Find all indices where the mask is True
    matching_indices = df[mask].index

    # Ensure there's exactly one match
    if len(matching_indices) == 1:
        return matching_indices[0]
    elif len(matching_indices) == 0:
        raise ValueError(f"No match found for the regions_pair ({region1}, {region2})")
    else:
        raise ValueError(
            f"Multiple matches found for the regions_pair ({region1}, {region2})"
        )


def plot_heatmap_using_distances_and_pvalues(
    data_sources_dfs: list[pd.DataFrame],
    variable: str,
    criteria: str,
    sources_labels: list[
        str
    ],  # Corresponding labels (names) for each source in data_sources_dfs
    source_type: str,
    distance_types: list[str],
    distance_labels: list[str],
    empirical_p_values_codon_frequencies: list[
        dict
    ],  # List of p-values corresponding to region pairs
    num_repetitions: int,  # Used for the p-value formatting
    df_regions_pairs: pd.DataFrame,  # DataFrame with region pairs
    format_pvalue: bool = False,
    dir_path: str | None = None,
) -> None:
    # Combine the data from all DataFrames
    df_combined_data = pd.concat([df[variable] for df in data_sources_dfs], axis=1)
    sources_labels = [label.replace("_antibodies", "") for label in sources_labels]
    df_combined_data.columns = sources_labels

    for distance_type, distance_label in zip(distance_types, distance_labels):
        if distance_type in ["euclidean", "manhattan", "kl", "jsd"]:
            distance_or_correlation_matrix = pdist(
                df_combined_data.transpose(),
                metric=lambda x, y, distance_type=distance_type: utils.compute_distance(
                    x=x, y=y, criteria=None, distance_type=distance_type
                ),
            )
            if not np.isfinite(distance_or_correlation_matrix).all():
                warning_message = f"Non-finite values found in the distance/correlation matrix (using type of '{distance_type}')."
                warnings.warn(warning_message, RuntimeWarning)
                print(warning_message)
                continue

            distance_or_correlation_matrix = squareform(distance_or_correlation_matrix)
            distance_or_correlation_matrix = pd.DataFrame(
                distance_or_correlation_matrix,
                columns=df_combined_data.columns,
                index=df_combined_data.columns,
            )
        elif distance_type in ["pearson", "spearman"]:
            distance_or_correlation_matrix = df_combined_data.corr(
                method=lambda x, y, distance_type=distance_type: utils.compute_distance(
                    x=x, y=y, criteria=None, distance_type=distance_type
                )
            )
        else:
            raise ValueError

        # Create annotation matrix that includes both distance/correlation and p-values
        annotations = distance_or_correlation_matrix.copy().astype(str)

        for i in range(distance_or_correlation_matrix.shape[0]):
            for j in range(distance_or_correlation_matrix.shape[1]):
                if i != j:
                    region1 = distance_or_correlation_matrix.index[i]
                    region2 = distance_or_correlation_matrix.columns[j]

                    # Get the pair index
                    pair_idx = get_regions_pair_index(
                        df_regions_pairs, region1, region2
                    )

                    # Extract the p-value
                    p_value = empirical_p_values_codon_frequencies[pair_idx][variable][
                        distance_type
                    ]

                    # Format the annotation with correlation/distance value and p-value
                    corr_value = distance_or_correlation_matrix.iloc[i, j]
                    if format_pvalue:
                        annotations.iloc[i, j] = (
                            f"{corr_value:.3g}\n{format_p_value(p_value, num_repetitions=num_repetitions).replace('p-value', 'p')}"
                        )
                    else:
                        annotations.iloc[i, j] = f"{corr_value:.3g}\np = {p_value:.3g}"
                else:
                    annotations.iloc[i, j] = (
                        f"{distance_or_correlation_matrix.iloc[i, j]:.3g}"
                    )

        # Mask the upper triangle
        mask = np.triu(np.ones_like(distance_or_correlation_matrix, dtype=bool), k=1)

        # Create a clustered correlation/distance heatmap of sources
        fig_width = FIG_FULL_WIDTH / 2 - MATPLOTLIB_PAD_INCHES
        fig_height = FIG_MAX_HEIGHT / 2 - MATPLOTLIB_PAD_INCHES
        fig_heatmap = plt.figure(figsize=(fig_width, fig_height))
        sns.heatmap(
            distance_or_correlation_matrix,
            mask=mask,
            cmap="Blues",
            annot=annotations,
            fmt="",
            yticklabels=True,
            cbar_kws={
                "label": distance_label,
                "shrink": 0.5,
                "pad": -0.2,
                "anchor": (0.0, 0.88),
            },
        )

        scale_left_right = 0.1  # Larger --> wider
        scale_top_bottom = 0  # Larger --> shorter
        plt.subplots_adjust(
            left=(1 - scale_left_right) * fig_heatmap.subplotpars.left,
            right=(1 + scale_left_right) * fig_heatmap.subplotpars.right,
            top=(1 - scale_top_bottom) * fig_heatmap.subplotpars.top,
            bottom=(1 + scale_top_bottom) * fig_heatmap.subplotpars.bottom,
        )

        plt.show()

        if dir_path is not None:
            fig_name = f"heatmap_{source_type}_criteria={criteria}_variable={variable}_distance_type={distance_type}"
            save_figure(fig_heatmap, dir_path, fig_name)


def get_figure_size(figure_like_object):
    # Check if the object has `get_size_inches` method directly
    if hasattr(figure_like_object, "get_size_inches"):
        fig = figure_like_object  # It's a standard matplotlib figure
    # Check if the object has a `fig` attribute (like seaborn.ClusterGrid)
    elif hasattr(figure_like_object, "fig") and hasattr(
        figure_like_object.fig, "get_size_inches"
    ):
        fig = figure_like_object.fig  # It's a seaborn ClusterGrid or similar
    else:
        raise ValueError(
            "Provided object does not contain a figure with `get_size_inches` method."
        )

    width, height = fig.get_size_inches()
    return width, height


def check_saved_figure_size(file_path, dpi=100):
    """Load the saved image and check its size in pixels, inches, and centimeters, printing in a single line.

    Args:
        file_path: Path to the saved image.
        dpi: The DPI used when saving the figure (default is 100).

    Prints the saved figure size in pixels, inches, and centimeters in one line.
    """
    # Load the saved image using PIL
    image = Image.open(file_path)
    width, height = image.size

    # Convert the size from pixels to inches (based on the DPI)
    width_in_inches = width / dpi
    height_in_inches = height / dpi

    # Convert inches to centimeters (1 inch = 2.54 cm)
    width_in_cm = width_in_inches * 2.54
    height_in_cm = height_in_inches * 2.54

    # Print the sizes in one line
    print(
        f"\tSaved size: {width_in_inches:.3f}x{height_in_inches:.3f} inches ({width_in_cm:.3f}x{height_in_cm:.3f} cm, {width}x{height} pixels)"
    )


def save_figure(
    fig,
    dir_path: str,
    fig_name: str,
    dpi: int = 300,
    add_pickle: bool = False,
    compact_display: bool = True,
) -> None:
    """Save a figure to a specified directory in PNG, SVG, PDF, and optionally PKL formats. This function
    calls the appropriate save method based on the figure type (matplotlib or plotnine).

    Args:
        fig: The figure object to save (matplotlib or plotnine figure).
        dir_path (str): Directory path where the figure will be saved.
        fig_name (str): Name to be used for the saved figure file.
        dpi (int): The resolution in dots per inch for PNG and PDF files. Default is 300.
        add_pickle (bool): Whether to save a pickle file of the figure object. Default is False.
        compact_display (bool): Whether to display compact download text. Default is True.
    """
    # Define the formats to save
    formats = ["png", "svg", "pdf"]

    # Create the output directory structure if not exists
    output_dir = Path(dir_path)

    html_links = []

    # Handle saving based on figure type (matplotlib or plotnine)
    if hasattr(fig, "savefig"):  # Matplotlib figure
        width, height = get_figure_size(fig)
        print(f"Saving {Path(fig_name).stem} figure...\n\tLocation: {output_dir}")
        print(f"\tRequested size: {width:.3f}x{height:.3f} inches")
        html_links = _save_matplotlib_figure(
            fig, output_dir, fig_name, dpi, formats, compact_display
        )
    elif hasattr(fig, "save"):  # Plotnine figure
        print(f"Saving {Path(fig_name).stem} figure...\n\tLocation: {output_dir}")
        html_links = _save_plotnine_figure(
            fig, output_dir, fig_name, dpi, formats, compact_display
        )
    else:
        raise TypeError(
            "The provided figure object does not have a recognized save method."
        )

    # Optionally save the figure object as a pickle file
    if add_pickle:
        html_link_pickle = _save_pickle(
            fig, output_dir / f"{fig_name}.pkl", compact_display
        )
        if html_link_pickle is not None:
            html_links.append(html_link_pickle)

    # Join all accumulated links and display them
    prefix_space = "".join(["&nbsp;"] * 17)
    display(HTML(f"{prefix_space}Download links: " + ", ".join(html_links)))


def _save_matplotlib_figure(
    fig, output_dir: Path, fig_name: str, dpi: int, formats: list, compact_display: bool
) -> list[str]:
    html_links = []
    save_args = {
        "png": {
            "dpi": dpi,
            "bbox_inches": "tight",
            "pad_inches": MATPLOTLIB_PAD_INCHES,
        },
        "svg": {"bbox_inches": "tight", "pad_inches": MATPLOTLIB_PAD_INCHES},
        "pdf": {
            "dpi": dpi,
            "bbox_inches": "tight",
            "pad_inches": MATPLOTLIB_PAD_INCHES,
        },
    }

    for fmt in formats:
        fig_path = output_dir / f"{fig_name}.{fmt}"
        fig_path.parent.mkdir(exist_ok=True, parents=True)
        fig.savefig(fig_path, **save_args[fmt])
        if fmt == "png":
            check_saved_figure_size(fig_path, dpi=dpi)
        html_link = get_download_link(fig_path, compact_display)
        html_links.append(html_link)
    return html_links


def _save_plotnine_figure(
    fig, output_dir: Path, fig_name: str, dpi: int, formats: list, compact_display: bool
) -> list[str]:
    html_links = []
    for fmt in formats:
        fig_path = output_dir / f"{fig_name}.{fmt}"
        fig_path.parent.mkdir(exist_ok=True, parents=True)
        # plotnine only supports 'dpi' argument for PNG and PDF
        save_args = {"dpi": dpi} if fmt in ["png", "pdf"] else {}
        fig.save(filename=str(fig_path), **save_args)
        if fmt == "png":
            check_saved_figure_size(fig_path, dpi=dpi)
        html_link = get_download_link(fig_path, compact_display)
        html_links.append(html_link)
    return html_links


def _save_pickle(fig, pickle_path: Path, compact_display: bool) -> str | None:
    try:
        pickle_path.parent.mkdir(exist_ok=True, parents=True)
        with open(pickle_path, "wb") as file:
            pickle.dump(fig, file)
        html_link = get_download_link(pickle_path, compact_display)
        return html_link
    except Exception as e:
        print(f"Error saving figure {pickle_path}: {e}")
        logging.error(f"Error saving figure {pickle_path}: %s", e)
        return None


def format_p_value(
    p_value: float,
    star_format: bool = False,
    num_repetitions: int | None = None,
    subscript_label: str | None = None,
) -> str:
    """Format a p-value for use in a professional-quality figure and optionally return the star notation for significance.
    It can also handle empirical p-values (p_value = 0) with the number of repetitions, and optional subscript labels.

    Args:
        p_value: The p-value to format.
        star_format: If True, returns the star significance format (e.g., *, **, ***, ****, NS).
        num_repetitions: Number of repetitions used for empirical p-value (relevant if p_value = 0).
        subscript_label: Extra label of the p-value symbol, shown as subscript.

    Returns:
        The formatted p-value with 'P' and no unnecessary trailing zeros.
            Uses 10^ notation with LaTeX-style formatting ($$) when appropriate.
    """
    # Prepare the formatted p-value label with optional subscript
    if subscript_label is None:
        formatted_p_value = "$P$"
    else:
        formatted_p_value = f"$P_{{{subscript_label}}}$"

    # Star format for significance levels
    if star_format:
        if p_value >= 0.05:
            return "NS"  # Not significant
        elif p_value < 0.0001:
            return "****"  # Four stars for P < 0.0001
        elif p_value < 0.001:
            return "***"
        elif p_value < 0.01:
            return "**"
        else:
            return "*"

    if p_value == 0 and num_repetitions is None:
        # Set the p-value as the smallest representable positive number in Python's float system
        p_value = sys.float_info.min

    # Handle empirical p-values with p_value = 0
    if p_value == 0:
        if num_repetitions >= 10000:
            exponent = -int(math.log10(num_repetitions))
            formatted_p_value += f" < $10^{{{exponent}}}$"
        elif num_repetitions >= 1000:
            formatted_p_value += " < 0.001"
        elif num_repetitions >= 100:
            formatted_p_value += " < 0.01"
        else:
            value = 1 / num_repetitions
            formatted_p_value += f" < {format_float(value)}"

    # Standard p-value formatting for non-zero p-values
    elif p_value >= 0.05:
        if format_float(p_value) == "1":
            formatted_p_value += " > 0.99"
        else:
            formatted_p_value += f" = {format_float(p_value)}"
    elif p_value < 1e-4:
        # For very small p-values, format as base × 10^exponent with LaTeX-style superscript
        exponent = int(f"{p_value:.1e}".split("e")[1])  # Extract exponent
        base = float(f"{p_value:.1e}".split("e")[0])  # Extract base
        base = (
            int(base) if base == int(base) else base
        )  # Remove .0 if it's a clean integer
        if p_value == sys.float_info.min:
            # The p-value was 0
            base += 0.1
            base = round(base, 1)
            formatted_p_value += f" < {base} × $10^{{{exponent}}}$"
        else:
            formatted_p_value += f" = {base} × $10^{{{exponent}}}$"
    else:
        formatted_p_value += (
            f" = {format_float(p_value, '.4f')}"  # Keep exact small values
        )

    return formatted_p_value


def get_distance_or_correlation(distance_type: str) -> str:
    """Determine if the given distance type is a distance or correlation.

    Args:
        distance_type: The type of distance to check.

    Returns:
        'distance' or 'correlation'
    """
    distance_types = ["euclidean", "manhattan", "kl", "jsd"]
    correlation_types = ["pearson", "spearman"]

    if distance_type in distance_types:
        return "distance"
    elif distance_type in correlation_types:
        return "correlation"
    else:
        raise ValueError(
            f"Invalid distance type: {distance_type}. Valid types are {distance_types + correlation_types}."
        )


def get_formatted_distance_type(distance_type: str) -> str:
    """Returns the formatted name of the distance type.

    Args:
        distance_type: The type of distance to format.

    Returns:
        The formatted name of the distance type.
    """
    distance_type_map = {
        "euclidean": "Euclidean",
        "manhattan": "Manhattan",
        "kl": "KL",
        "jsd": "JSD",
        "pearson": "Pearson",
        "spearman": "Spearman",
    }

    if distance_type not in distance_type_map:
        raise ValueError(
            f"Invalid distance type: {distance_type}. Valid types are {list(distance_type_map.keys())}."
        )

    return distance_type_map[distance_type]


def get_download_link(file_path, compact_display=True, display=False):
    file_path = Path(file_path)
    if compact_display:
        download_text = file_path.suffix.lstrip(".")
    else:
        download_text = f"Press here to download {file_path.name}"
    html_link = f'<a href="/files/{file_path}" target="_blank" download="{file_path.name}">{download_text}</a>'
    if display:
        from IPython.display import display as ipython_display

        ipython_display(HTML(html_link))
    else:
        return html_link


def format_float(value: float, format_spec: str = ".2f") -> str:
    """Format a float using the provided format spec and remove unnecessary trailing zeros and decimal point."""
    return f"{value:{format_spec}}".rstrip("0").rstrip(".")


def plot_combined_distributions(
    df_list: list[pd.DataFrame],
    labels: list[str],
    variable: str,
    criteria: str,
    distance_type: str,
    title: str,
    source_type: str,
    dir_path: str | None = None,
    num_samples: int | None = None,
) -> None:
    """Plot combined distributions of distances between data units from the same and different criteria.

    Args:
        df_list: List of DataFrames with data units.
        labels: List of corresponding labels for each data unit.
        variable: The name of the variable column to use for distance calculation.
        criteria: The criteria name of the labels (e.g., 'disease', 'vaccine').
        distance_type: The type of distance to compute. Should be one of the distance types accepted by utils.compute_distance function.
        title: Title of the plot.
        source_type: The source type for the naming convention of the saved plot.
        dir_path: Directory path to save the plot.
        num_samples: The number of random samples to take for distance calculation. If None, do not sample.
    """
    # Set random seed for reproducibility
    random.seed(42)

    # Convert labels to Series
    labels_series = pd.Series(labels)

    # Calculate distances
    distances_df = utils.compute_distance_combinations(
        df_list, labels, variable, criteria, distance_type, num_samples
    )

    # Capitalize group labels
    distances_df["group"] = distances_df["group"].str.capitalize()

    # Perform one-sided Mann-Whitney U test
    same_criteria_distances = distances_df[distances_df["group"] == f"Same {criteria}"][
        "distance"
    ]
    different_criteria_distances = distances_df[
        distances_df["group"] == f"Different {criteria}s"
    ]["distance"]

    if same_criteria_distances.empty or different_criteria_distances.empty:
        raise ValueError(
            "One of the groups has no distances computed. Check the input data and parameters."
        )

    distance_or_correlation = get_distance_or_correlation(distance_type)
    if distance_or_correlation == "distance":
        _, p_value = mannwhitneyu(
            same_criteria_distances, different_criteria_distances, alternative="less"
        )
    else:
        _, p_value = mannwhitneyu(
            same_criteria_distances, different_criteria_distances, alternative="greater"
        )

    # Print raw p-value for verification
    print(f"p-value = {p_value:.4g}")

    sns.set_palette("colorblind")

    # Plot combined violin and boxplot
    fig_width = FIG_FULL_WIDTH * 2 / 3 - MATPLOTLIB_PAD_INCHES
    fig_height = FIG_MAX_HEIGHT / 3 - MATPLOTLIB_PAD_INCHES
    fig_boxviolin = plt.figure(figsize=(fig_width, fig_height))
    sns.violinplot(
        x="group",
        y="distance",
        data=distances_df,
        inner="box",
        alpha=0.6,
        zorder=10,
        order=[f"Same {criteria}", f"Different {criteria}s"],
        cut=0,
    )

    # Calculate mean lines
    for group, color in zip(
        [f"Same {criteria}", f"Different {criteria}s"],
        sns.color_palette("colorblind", 2),
    ):
        group_data = distances_df[distances_df["group"] == group]["distance"]
        mean = group_data.mean()
        plt.axhline(
            y=mean,
            color=color,
            linestyle="--",
            linewidth=1,
            label=f"{group}: mean = {format_float(mean, '.3f')}",
        )

    plt.ylabel(
        f"{get_formatted_distance_type(distance_type)} {distance_or_correlation}"
    )
    plt.xlabel("")
    annotation = format_p_value(p_value)
    # Create a "dummy" plot element to add the annotation text in the legend
    plt.plot([], [], " ", label=annotation)
    plt.legend(loc="upper center", frameon=False)
    plt.show()

    if dir_path is not None:
        save_figure(
            fig_boxviolin,
            dir_path,
            fig_name=f"{distance_type}_distances_boxplot_violin_{source_type}_criteria={criteria}_variable={variable}",
        )

    # Plot histograms
    fig_width = FIG_FULL_WIDTH / 2 - MATPLOTLIB_PAD_INCHES
    fig_height = FIG_MAX_HEIGHT / 3 - MATPLOTLIB_PAD_INCHES
    fig_hist = plt.figure(figsize=(fig_width, fig_height))
    line_palette = [
        tuple(np.array(colorblind_palette_2[0]) * 0.65),
        tuple(np.array(colorblind_palette_2[1]) * 0.65),
    ]
    sns.histplot(
        same_criteria_distances,
        color=colorblind_palette_2[0],
        label=f"Same {criteria}",
        alpha=0.55,
        edgecolor=None,
        linewidth=0,
    )

    plt.axvline(
        same_criteria_distances.mean(),
        color=line_palette[0],
        linestyle="--",
        linewidth=1,
        zorder=5,
        label=f"Mean = {format_float(same_criteria_distances.mean(), '.3f')}",
    )
    plt.axvline(
        same_criteria_distances.median(),
        color=line_palette[0],
        linestyle="-",
        linewidth=1,
        zorder=5,
        label=f"Median = {format_float(same_criteria_distances.median(), '.3f')}",
    )

    sns.histplot(
        different_criteria_distances,
        color=colorblind_palette_2[1],
        label=f"Different {criteria}s",
        alpha=0.55,
        edgecolor=None,
        linewidth=0,
    )

    plt.axvline(
        different_criteria_distances.mean(),
        color=line_palette[1],
        linestyle="--",
        linewidth=1,
        zorder=5,
        label=f"Mean = {format_float(different_criteria_distances.mean(), '.3f')}",
    )
    plt.axvline(
        different_criteria_distances.median(),
        color=line_palette[1],
        linestyle="-",
        linewidth=1,
        zorder=5,
        label=f"Median = {format_float(different_criteria_distances.median(), '.3f')}",
    )

    plt.xlabel(
        f"{get_formatted_distance_type(distance_type)} {distance_or_correlation}"
    )
    plt.ylabel("Count")
    ax = plt.gca()  # Get the current axis for further adjustments
    # Get current handles and labels from the plot
    handles, labels = plt.gca().get_legend_handles_labels()
    # Reorder the handles and labels (first 3 in first column, others in second column)
    order = [
        4,
        5,
        1,
        3,
        0,
        2,
    ]  # Row 1: first group, median, mean; row 2: second group, median, mean
    # Create the legend with reordered handles and labels
    plt.legend(
        [handles[idx] for idx in order],
        [labels[idx] for idx in order],
        bbox_to_anchor=(0, 1.22),
        loc="upper left",
        frameon=False,
        ncol=3,
    )
    annotation = format_p_value(p_value)
    plt.annotate(
        annotation, xy=(0.978, 0.62), xycoords="axes fraction", ha="right", va="top"
    )

    ax.yaxis.set_major_locator(
        MaxNLocator(5)
    )  # Automatically sets around 5 ticks on the y-axis

    sns.despine()

    scale_left_right = 0.1  # Larger --> wider
    scale_top_bottom = 0  # Larger --> shorter
    plt.subplots_adjust(
        left=(1 - scale_left_right) * fig_hist.subplotpars.left,
        right=(1 + scale_left_right) * fig_hist.subplotpars.right,
        top=(1 - scale_top_bottom) * fig_hist.subplotpars.top,
        bottom=(1 + scale_top_bottom) * fig_hist.subplotpars.bottom,
    )

    plt.show()

    if dir_path is not None:
        save_figure(
            fig_hist,
            dir_path,
            fig_name=f"{distance_type}_distances_histogram_{source_type}_criteria={criteria}_variable={variable}",
        )

    # Initialize lists to collect data
    combined_value_distances = []
    combined_value_groups = []
    combined_value_labels = []
    num_units_per_value = {}

    # Process each unique value (lexicographically sorted)
    for value in sorted(labels_series.unique()):
        # Filter pairs involving the specific criteria value
        same_value_indices = [
            i for i in range(len(labels_series)) if labels_series[i] == value
        ]
        if len(same_value_indices) == 1:
            logging.warning("Skipped %s value since it has only 1 data unit", value)
            continue  # Skip and do not add to plot

        # Count the number of units for the current value
        num_units_per_value[value] = len(same_value_indices)

        different_value_indices = [
            i for i in range(len(labels_series)) if labels_series[i] != value
        ]

        # Generate combinations for 'same' and 'different'
        same_value_combinations = list(combinations(same_value_indices, 2))
        different_value_combinations = [
            (i, j) for i in same_value_indices for j in different_value_indices
        ]

        # Sample combinations if needed
        if num_samples is not None:
            same_value_combinations = random.sample(
                same_value_combinations, min(num_samples, len(same_value_combinations))
            )
            different_value_combinations = random.sample(
                different_value_combinations,
                min(num_samples, len(different_value_combinations)),
            )

        # Calculate distances for the specific criteria value
        for idx1, idx2 in same_value_combinations:
            unit1 = df_list[idx1]
            unit2 = df_list[idx2]
            dist = utils.compute_distance(
                unit1, unit2, criteria=variable, distance_type=distance_type
            )
            combined_value_groups.append(f"Same {criteria}")
            combined_value_distances.append(dist)
            combined_value_labels.append(f"{value}")

        for idx1, idx2 in different_value_combinations:
            unit1 = df_list[idx1]
            unit2 = df_list[idx2]
            dist = utils.compute_distance(
                unit1, unit2, criteria=variable, distance_type=distance_type
            )
            combined_value_groups.append(f"Different {criteria}s")
            combined_value_distances.append(dist)
            combined_value_labels.append(f"{value}")

    # Create a combined DataFrame
    combined_df = pd.DataFrame(
        {
            "distance": combined_value_distances,
            "group": combined_value_groups,
            "criteria_value": combined_value_labels,
        }
    )

    # Plot the combined split violin plot
    fig_width = FIG_FULL_WIDTH - MATPLOTLIB_PAD_INCHES
    fig_height = FIG_MAX_HEIGHT / 3 - MATPLOTLIB_PAD_INCHES
    fig_value = plt.figure(figsize=(fig_width, fig_height))

    num_criteria_values = len(num_units_per_value)
    violin_gap = 0.08 if num_criteria_values <= 6 else 0.22
    mean_point_size = 7 if num_criteria_values <= 6 else 2
    p_value_x_offset = 0.45 if num_criteria_values <= 6 else 0.47

    ax = sns.violinplot(
        x="criteria_value",
        y="distance",
        hue="group",
        data=combined_df,
        split=True,
        gap=violin_gap,
        inner="quart",
        palette="Set2",
        cut=0,
        linewidth=0.4,
        density_norm="width",
    )

    # Add mean lines and annotate p-values
    means = (
        combined_df.groupby(["criteria_value", "group"])["distance"]
        .mean()
        .reset_index()
    )

    for idx, value in enumerate(
        sorted(num_units_per_value.keys())
    ):  # Sorted lexicographically
        for group, color in zip(
            [f"Same {criteria}", f"Different {criteria}s"], sns.color_palette("Set2", 2)
        ):
            if not means[
                (means["criteria_value"] == value) & (means["group"] == group)
            ].empty:
                mean_val = means[
                    (means["criteria_value"] == value) & (means["group"] == group)
                ]["distance"].values[0]
                x_pos = sorted(num_units_per_value.keys()).index(value)
                plt.scatter(
                    x=x_pos - 0.12 if group == f"Same {criteria}" else x_pos + 0.12,
                    y=mean_val,
                    color="black",
                    zorder=3,
                    s=mean_point_size,
                    label="_nolegend_",
                )

        # Compute p-values for same vs different
        same_distances = combined_df[
            (combined_df["criteria_value"] == value)
            & (combined_df["group"] == f"Same {criteria}")
        ]["distance"]
        different_distances = combined_df[
            (combined_df["criteria_value"] == value)
            & (combined_df["group"] == f"Different {criteria}s")
        ]["distance"]

        if same_distances.empty or different_distances.empty:
            raise ValueError(
                "One of the groups has no distances computed. Check the input data and parameters."
            )

        distance_or_correlation = get_distance_or_correlation(distance_type)
        if distance_or_correlation == "distance":
            _, p_value = mannwhitneyu(
                same_distances, different_distances, alternative="less"
            )
        else:
            _, p_value = mannwhitneyu(
                same_distances, different_distances, alternative="greater"
            )

        # Annotate p-value for each comparison with alternating y positions and rotated text
        y_pos = max(combined_df["distance"]) * 0.5
        plt.text(
            x_pos - p_value_x_offset,
            y_pos,
            format_p_value(p_value),
            ha="center",
            va="center",
            rotation=90,
        )

    # Add x-labels with n = <number of values>
    new_labels = [
        f"{value} (n = {num_units_per_value[value]})"
        for value in sorted(num_units_per_value.keys())
    ]
    plt.xticks(np.arange(len(new_labels)), new_labels, rotation=30, ha="right")

    plt.xlabel(capitalize_first_word(criteria))
    plt.ylabel(
        f"{get_formatted_distance_type(distance_type)} {distance_or_correlation}"
    )

    plt.legend(bbox_to_anchor=(0, 1.07), loc="upper left", frameon=False, ncol=2)

    scale_left_right = 0.204  # Larger --> wider
    scale_top_bottom = 0
    plt.subplots_adjust(
        left=(1 - scale_left_right) * fig_value.subplotpars.left,
        right=(1 + scale_left_right) * fig_value.subplotpars.right,
        top=(1 - scale_top_bottom) * fig_value.subplotpars.top,
        bottom=(1 + scale_top_bottom) * fig_value.subplotpars.bottom,
    )

    sns.despine()
    plt.show()

    if dir_path is not None:
        fig_name = f"{distance_type}_distances_violin_{source_type}_criteria={criteria}_variable={variable}"
        save_figure(fig_value, dir_path, fig_name)


def plot_codon_classification_stats(
    seq_list1,
    seq_list2,
    process_only_silent_mutations=False,
    compute_pvalues=False,
    sampling_method="semi_no_overlap",
    client=None,
    dir_path=None,
):
    """Process aligned sequence pairs, print overall mutation counts, and plot both a boxplot
    (showing the distribution, across sequence pairs, of the percentage of codons in each
    codon match/mismatch category) and a bar plot (showing overall frequency in percentage).
    Then also plot the synonymous-mutation matrices in three modes using plot_transformation_matrices().

    The x-axis categories are ordered as follows:
        Match, number of mutations, number of insertions, number of deletions,
        Mixed indels, Mixed indels and mutations, Unclassified

    For both plots, each x-axis label is appended with "(n = <total number>)",
    and the title includes "(n = <overall total>)".

    Args:
        seq_list1 (list of str): List of query sequences
        seq_list2 (list of str): List of reference sequences
        process_only_silent_mutations (bool): If True, only silent mutations are processed
        compute_pvalues (bool): If True, the p-values will be computed and displayed
        sampling_method (str):
            If "bootstrap", the method is bootstrap which means that each sample size is
            the original sequences size (denote as L) and overlap of sequences between
            samples exists.
            If "semi_no_overlap" then each sample size is half: L/2 and overlap between
            samples does not exist inside the same iteration but exists in different
            iterations.
            If "no_overlap" then each sample size is L/(2 * #iterations) and overlap
            between samples does not exist at all.
        client (dask client or None): If provided, run some of the code in parallel using the dask client object
        dir_path (str or None): Directory path to save the plots (if provided)
    """
    results = utils.process_sequences_list(
        seq_list1, seq_list2, process_only_silent_mutations
    )
    overall_counts = results["overall_counts"]
    per_sequence_percentages = results["per_sequence_percentages"]
    syn_mutation_matrices = results["syn_mutation_matrices"]
    syn_mutation_matrix_null_model1 = results["syn_mutation_matrix_null_model1"]
    syn_mutation_matrix_null_model2 = results["syn_mutation_matrix_null_model2"]

    print("Overall mutation counts:")
    for mutation, count in overall_counts.items():
        print(f"  {mutation}: {count:,}")

    # Sort codon match/mismatch categories for display
    def sort_key(label):
        base = label.split(" (")[0]
        has_paren = 1 if " (" in label else 0

        if base.lower() == "mixed indels and mutations":
            return (5, 0, 0)
        if base.lower() == "mixed indels":
            return (4, 0, 0)
        if base.lower() == "unclassified":
            return (6, 0, 0)
        if base.startswith("Match"):
            return (0, 0, has_paren)
        if "mutation" in base:
            try:
                num = int(base.split()[0])
            except ValueError:
                num = 1
            return (1, num, has_paren)
        if "insertion" in base:
            try:
                num = int(base.split()[0])
            except ValueError:
                num = 1
            return (2, num, has_paren)
        if "deletion" in base:
            try:
                num = int(base.split()[0])
            except ValueError:
                num = 1
            return (3, num, has_paren)
        return (7, base, has_paren)

    # Prepare data and labels in sorted order
    sorted_labels = sorted(per_sequence_percentages.keys(), key=sort_key)
    sorted_boxplot_data = [per_sequence_percentages[l] for l in sorted_labels]
    sorted_bar_counts = [overall_counts[l] for l in sorted_labels]
    total_overall = sum(overall_counts.values())
    sorted_bar_freqs = [(c / total_overall) * 100 for c in sorted_bar_counts]
    sorted_labels_n = [f"{l} (n = {overall_counts[l]:,})" for l in sorted_labels]

    # Boxplot
    if process_only_silent_mutations:
        _fig_w = FIG_FULL_WIDTH / 3
    else:
        _fig_w = FIG_FULL_WIDTH
    fig_w = _fig_w - MATPLOTLIB_PAD_INCHES
    fig_h = FIG_MAX_HEIGHT / 3 - MATPLOTLIB_PAD_INCHES
    fig1 = plt.figure(figsize=(fig_w, fig_h))
    BOX_COLOR = "#0173B2"
    ax = sns.boxplot(
        data=sorted_boxplot_data,
        showfliers=False,
        color=BOX_COLOR,
    )
    ax.set_xlabel("Codon match/mismatch category")
    ax.set_ylabel("Percentage of codon pairs per alignment (%)")
    ax.set_xticklabels(sorted_labels_n, rotation=30, ha="right")

    scale_left_right = 0.1  # Larger --> wider
    scale_top_bottom = -0.1  # Larger --> shorter
    plt.subplots_adjust(
        left=(1 - scale_left_right) * fig1.subplotpars.left,
        right=(1 + scale_left_right) * fig1.subplotpars.right,
        top=(1 - scale_top_bottom) * fig1.subplotpars.top,
        bottom=(1 + scale_top_bottom) * fig1.subplotpars.bottom,
    )

    sns.despine(ax=ax)
    plt.show()
    if dir_path:
        save_figure(
            fig1,
            dir_path,
            f"boxplot_codon_classification_stats_process_only_silent_mutations={process_only_silent_mutations}",
        )

    # Bar plot
    fig2 = plt.figure(figsize=(fig_w, fig_h))
    BAR_COLOR = "#ADD8E6"
    ax = sns.barplot(
        x=sorted_labels_n,
        y=sorted_bar_freqs,
        color=BAR_COLOR,
        errorbar=None,
    )
    plt.ylabel("Percentage (%)")
    ax.set_xlabel("Codon match/mismatch category")
    ax.set_ylabel("Percentage of codon pairs across all alignments (%)")
    ax.set_xticklabels(sorted_labels_n, rotation=30, ha="right")
    bars = ax.containers[0]
    bar_labels = []
    for v in sorted_bar_freqs:
        if v == 0:
            bar_labels.append("0%")
        elif v < 0.05:
            bar_labels.append("< 0.1%")
        else:
            bar_labels.append(f"{v:.1f}%")

    ax.bar_label(bars, labels=bar_labels, padding=1)

    scale_left_right = 0.1  # Larger --> wider
    scale_top_bottom = -0.1  # Larger --> shorter
    plt.subplots_adjust(
        left=(1 - scale_left_right) * fig2.subplotpars.left,
        right=(1 + scale_left_right) * fig2.subplotpars.right,
        top=(1 - scale_top_bottom) * fig2.subplotpars.top,
        bottom=(1 + scale_top_bottom) * fig2.subplotpars.bottom,
    )

    sns.despine(ax=ax)
    plt.show()
    if dir_path:
        save_figure(
            fig2,
            dir_path,
            f"barplot_codon_classification_stats_process_only_silent_mutations={process_only_silent_mutations}",
        )

    # Plot the synonymous-mutation matrices in three modes:
    # In "normalized_by_row_codons", normalize by the off-diagonal sum of each row.
    # In "normalized_by_total_codons", normalize by the off-diagonal sum of the matrix.
    # In "counts", display the counts without normalization.
    print("Raw mutation counts:")
    for annotate in [True, False]:
        fig_counts_matrix = plot_transformation_matrices(
            syn_mutation_matrices, method="counts", annotate=annotate
        )
        if dir_path:
            save_figure(
                fig_counts_matrix,
                dir_path,
                f"transformation_matrices_counts_process_only_silent_mutations={process_only_silent_mutations}_annotate={annotate}",
            )

    print("Mutation probabilities normalized by total codons (excluding diagonal):")
    for annotate in [True, False]:
        fig_normalized_by_total_codons_matrix = plot_transformation_matrices(
            syn_mutation_matrices,
            method="normalized_by_total_codons",
            annotate=annotate,
        )
        if dir_path:
            save_figure(
                fig_normalized_by_total_codons_matrix,
                dir_path,
                f"transformation_matrices_normalized_by_total_codons_process_only_silent_mutations={process_only_silent_mutations}_annotate={annotate}",
            )

    print("Mutation probabilities normalized by row codons (excluding diagonal):")
    for annotate in [True, False]:
        fig_normalized_by_row_codons_matrix = plot_transformation_matrices(
            syn_mutation_matrices,
            method="normalized_by_row_codons",
            null_model=syn_mutation_matrix_null_model1,
            annotate=annotate,
        )
        if dir_path:
            save_figure(
                fig_normalized_by_row_codons_matrix,
                dir_path,
                f"transformation_matrices_normalized_process_only_silent_mutations={process_only_silent_mutations}_annotate={annotate}",
            )

    print("Null model 1: row-normalized mutation probabilities (excluding diagonal):")
    for annotate in [True, False]:
        fig_normalized_by_row_codons_matrix_null_model1 = plot_transformation_matrices(
            syn_mutation_matrices,
            method="normalized_by_row_codons",
            null_model=syn_mutation_matrix_null_model1,
            display_null_model_instead=True,
            annotate=annotate,
        )
        if dir_path:
            save_figure(
                fig_normalized_by_row_codons_matrix_null_model1,
                dir_path,
                f"transformation_matrices_normalized_null_model1_process_only_silent_mutations={process_only_silent_mutations}_annotate={annotate}",
            )

    print("Null model 2: row-normalized mutation probabilities (excluding diagonal):")
    for annotate in [True, False]:
        fig_normalized_by_row_codons_matrix_null_model2 = plot_transformation_matrices(
            syn_mutation_matrices,
            method="normalized_by_row_codons",
            null_model=syn_mutation_matrix_null_model2,
            display_null_model_instead=True,
            annotate=annotate,
        )
        if dir_path:
            save_figure(
                fig_normalized_by_row_codons_matrix_null_model2,
                dir_path,
                f"transformation_matrices_normalized_null_model2_process_only_silent_mutations={process_only_silent_mutations}_annotate={annotate}",
            )

    print("Observed vs. null model 1: row-normalized mutation probability ratios:")
    for annotate in [True, False]:
        (
            fig_normalized_by_row_codons_matrix_observed_vs_null_model1,
            syn_mutation_matrices_observed_vs_null_model1,
        ) = plot_transformation_matrices(
            syn_mutation_matrices,
            method="normalized_by_row_codons",
            null_model=syn_mutation_matrix_null_model1,
            display_ratios_instead=True,
            annotate=annotate,
        )
        if dir_path:
            save_figure(
                fig_normalized_by_row_codons_matrix_observed_vs_null_model1,
                dir_path,
                f"transformation_matrices_normalized_observed_vs_null_model1_process_only_silent_mutations={process_only_silent_mutations}_annotate={annotate}",
            )

    print("Observed vs. null model 2: row-normalized mutation probability ratios:")
    for annotate in [True, False]:
        (
            fig_normalized_by_row_codons_matrix_observed_vs_null_model2,
            syn_mutation_matrices_observed_vs_null_model2,
        ) = plot_transformation_matrices(
            syn_mutation_matrices,
            method="normalized_by_row_codons",
            null_model=syn_mutation_matrix_null_model2,
            display_ratios_instead=True,
            annotate=annotate,
        )
        if dir_path:
            save_figure(
                fig_normalized_by_row_codons_matrix_observed_vs_null_model2,
                dir_path,
                f"transformation_matrices_normalized_observed_vs_null_model2_process_only_silent_mutations={process_only_silent_mutations}_annotate={annotate}",
            )

    # Compute p-values and plot the relevant figures
    if compute_pvalues:
        # Generate num_sample_pairs pairs of resampled sequence subsets, then compute
        # observed and both null-model mutation matrices for each pair
        num_sample_pairs = 100  # Number of pairs of resampled subsets
        (
            null_model1_matrices_pairs_list,
            null_model2_matrices_pairs_list,
            observed_matrices_pairs_list,
        ) = compute_matrices_pairs(
            seq_list1,
            seq_list2,
            process_only_silent_mutations,
            sampling_method,
            num_sample_pairs,
            client=client,
            random_seed=42,
            verbose=True,
        )

        # For each mutation matrices sample, compute the heatmap ratio values
        syn_mutation_matrices_observed_vs_null_model1_sample_list = []
        syn_mutation_matrices_null_model1_vs_null_model1_sample_list = []
        print("Figures for null model 1 (showing every 10th sample):")
        for i in range(num_sample_pairs):
            sample_num = i + 1
            show_sample_plot = (sample_num == 1) or (sample_num % 10 == 0)
            if show_sample_plot:
                print(f"Sample #{sample_num}/{num_sample_pairs}")
                print(
                    "Sample: Observed vs. null model 1: row-normalized mutation probability ratios (excluding diagonal):"
                )
            _, syn_mutation_matrices_observed_vs_null_model1_sample = (
                plot_transformation_matrices(
                    observed_matrices_pairs_list[i][0],
                    method="normalized_by_row_codons",
                    null_model=null_model1_matrices_pairs_list[i][0],
                    display_ratios_instead=True,
                    show_plot=show_sample_plot,
                )
            )
            syn_mutation_matrices_observed_vs_null_model1_sample_list.append(
                syn_mutation_matrices_observed_vs_null_model1_sample
            )

            # Null-model comparison for the magnitude test
            if show_sample_plot:
                print(
                    "Sample: Null model 1 vs. null model 1: row-normalized mutation probability ratios (excluding diagonal):"
                )
            _, syn_mutation_matrices_null_model1_vs_null_model1_sample = (
                plot_transformation_matrices(
                    observed_matrices_pairs_list[i][0],
                    method="normalized_by_row_codons",
                    null_model=null_model1_matrices_pairs_list[i],
                    display_ratios_instead=True,
                    show_plot=show_sample_plot,
                )
            )
            syn_mutation_matrices_null_model1_vs_null_model1_sample_list.append(
                syn_mutation_matrices_null_model1_vs_null_model1_sample
            )

        # Compute the p-values (empirically for each cell in each matrix)
        for test_significance_of in ["direction", "magnitude"]:
            print(f"Test significance of {test_significance_of}")
            if test_significance_of == "direction":
                sample_list = syn_mutation_matrices_observed_vs_null_model1_sample_list
            elif test_significance_of == "magnitude":
                sample_list = (
                    syn_mutation_matrices_null_model1_vs_null_model1_sample_list
                )
            else:
                raise ValueError
            pvalues1 = compute_empirical_pvalues_for_observed_vs_null_model_ratio(
                syn_mutation_matrices_observed_vs_null_model1,
                sample_list,
                test_significance_of=test_significance_of,
            )

            for annotate in [True, False]:
                fig_emp_pvals1 = plot_empirical_pvalues_heatmaps(
                    pvalues1, num_sample_pairs, annotate
                )
                if dir_path:
                    save_figure(
                        fig_emp_pvals1,
                        dir_path,
                        f"empirical_pvalues_for_observed_vs_null_model1_ratio_test_significance_of={test_significance_of}_process_only_silent_mutations={process_only_silent_mutations}_sampling_method={sampling_method}_annotate={annotate}",
                    )

        # Repeat the same for model2
        # For each mutation matrices sample, compute the heatmap ratio values
        syn_mutation_matrices_observed_vs_null_model2_sample_list = []
        syn_mutation_matrices_null_model2_vs_null_model2_sample_list = []
        print("Figures for null model 2 (showing every 10th sample):")
        for i in range(num_sample_pairs):
            sample_num = i + 1
            show_sample_plot = (sample_num == 1) or (sample_num % 10 == 0)
            if show_sample_plot:
                print(f"Sample #{sample_num}/{num_sample_pairs}")
                print(
                    "Sample: Observed vs. null model 2: row-normalized mutation probability ratios (excluding diagonal):"
                )
            _, syn_mutation_matrices_observed_vs_null_model2_sample = (
                plot_transformation_matrices(
                    observed_matrices_pairs_list[i][0],
                    method="normalized_by_row_codons",
                    null_model=null_model2_matrices_pairs_list[i][0],
                    display_ratios_instead=True,
                    show_plot=show_sample_plot,
                )
            )
            syn_mutation_matrices_observed_vs_null_model2_sample_list.append(
                syn_mutation_matrices_observed_vs_null_model2_sample
            )

            # Null-model comparison for the magnitude test
            if show_sample_plot:
                print(
                    "Sample: Null model 2 vs. null model 2: row-normalized mutation probability ratios (excluding diagonal):"
                )
            _, syn_mutation_matrices_null_model2_vs_null_model2_sample = (
                plot_transformation_matrices(
                    observed_matrices_pairs_list[i][0],
                    method="normalized_by_row_codons",
                    null_model=null_model2_matrices_pairs_list[i],
                    display_ratios_instead=True,
                    show_plot=show_sample_plot,
                )
            )
            syn_mutation_matrices_null_model2_vs_null_model2_sample_list.append(
                syn_mutation_matrices_null_model2_vs_null_model2_sample
            )

        # Compute the p-values (empirically for each cell in each matrix)
        for test_significance_of in ["direction", "magnitude"]:
            print(f"Test significance of {test_significance_of}")
            if test_significance_of == "direction":
                sample_list = syn_mutation_matrices_observed_vs_null_model2_sample_list
            elif test_significance_of == "magnitude":
                sample_list = (
                    syn_mutation_matrices_null_model2_vs_null_model2_sample_list
                )
            else:
                raise ValueError
            pvalues2 = compute_empirical_pvalues_for_observed_vs_null_model_ratio(
                syn_mutation_matrices_observed_vs_null_model2,
                sample_list,
                test_significance_of=test_significance_of,
            )

            for annotate in [True, False]:
                fig_emp_pvals2 = plot_empirical_pvalues_heatmaps(
                    pvalues2, num_sample_pairs, annotate
                )
                if dir_path:
                    save_figure(
                        fig_emp_pvals2,
                        dir_path,
                        f"empirical_pvalues_for_observed_vs_null_model2_ratio_test_significance_of={test_significance_of}_process_only_silent_mutations={process_only_silent_mutations}_sampling_method={sampling_method}_annotate={annotate}",
                    )


def _slice_by_indices(seq_like, idx):
    """Supports pandas Series (iloc) or plain lists/arrays."""
    try:
        iloc = seq_like.iloc
        return list(iloc[idx])
    except AttributeError:
        return [seq_like[i] for i in idx]


def _process_one_pair(seq_list1, seq_list2, idx1, idx2, process_only_silent_mutations):
    # First sample
    s1_a = _slice_by_indices(seq_list1, idx1)
    s2_a = _slice_by_indices(seq_list2, idx1)
    M_a = utils.process_sequences_list(s1_a, s2_a, process_only_silent_mutations)

    # Second sample
    s1_b = _slice_by_indices(seq_list1, idx2)
    s2_b = _slice_by_indices(seq_list2, idx2)
    M_b = utils.process_sequences_list(s1_b, s2_b, process_only_silent_mutations)

    # Save each pair of null model matrices (notation: nm = null model)
    nm1_pair = (
        M_a["syn_mutation_matrix_null_model1"],
        M_b["syn_mutation_matrix_null_model1"],
    )
    nm2_pair = (
        M_a["syn_mutation_matrix_null_model2"],
        M_b["syn_mutation_matrix_null_model2"],
    )
    obs_pair = (M_a["syn_mutation_matrices"], M_b["syn_mutation_matrices"])

    return nm1_pair, nm2_pair, obs_pair


def _make_index_pairs(L, num_sample_pairs, sampling_method, rng):
    index_pool = list(range(L))
    pairs = []

    if sampling_method == "bootstrap":
        SAMPLE_SIZE = L
        for _ in range(num_sample_pairs):
            # Two bootstrap samples, each of L indices with replacement
            pairs.append(
                (
                    rng.choices(index_pool, k=SAMPLE_SIZE),
                    rng.choices(index_pool, k=SAMPLE_SIZE),
                )
            )

    elif sampling_method == "semi_no_overlap":
        # Each sample uses half the dataset, so the two samples in the pair don't
        # overlap (can overlap between different iterations)
        SAMPLE_SIZE = L // 2
        for _ in range(num_sample_pairs):
            # New permutation each iteration; split into two disjoint halves
            perm = rng.sample(index_pool, L)
            pairs.append((perm[:SAMPLE_SIZE], perm[SAMPLE_SIZE : 2 * SAMPLE_SIZE]))

    elif sampling_method == "no_overlap":
        # Each sample uses half the dataset divided by num_sample_pairs, so the two samples
        # in the pair don't overlap (also don't overlap between different iterations)
        SAMPLE_SIZE = L // (2 * num_sample_pairs)
        # Perform one global shuffle, then split the indices into 2*num_sample_pairs equal-sized subsets
        perm_global = rng.sample(index_pool, L)
        cutoff = 2 * num_sample_pairs * SAMPLE_SIZE  # ignore any remainder beyond this
        perm_global = perm_global[:cutoff]
        for i in range(num_sample_pairs):
            # Select two nonoverlapping blocks from the shuffled indices
            start = 2 * i * SAMPLE_SIZE
            mid = start + SAMPLE_SIZE
            end = mid + SAMPLE_SIZE
            pairs.append((perm_global[start:mid], perm_global[mid:end]))
    else:
        raise ValueError(f"Unknown sampling_method: {sampling_method}")

    return pairs


def compute_matrices_pairs(
    seq_list1,
    seq_list2,
    process_only_silent_mutations,
    sampling_method,
    num_sample_pairs,
    client=None,
    random_seed=42,
    verbose=True,
):
    """Returns (null_model1_matrices_pairs_list, null_model2_matrices_pairs_list, observed_matrices_pairs_list).

    - Parallel via Dask futures if `client` is not None.
    - Serial fallback if `client is None`.
    """

    L = len(seq_list1)
    # Set random seed for reproducibility
    rng = random.Random(random_seed)
    idx_pairs = _make_index_pairs(L, num_sample_pairs, sampling_method, rng)

    nm1_list, nm2_list, obs_list = [], [], []

    if client is None:
        # Process samples serially
        for i, (idx1, idx2) in enumerate(idx_pairs):
            t0 = perf_counter()
            nm1_pair, nm2_pair, obs_pair = _process_one_pair(
                seq_list1, seq_list2, idx1, idx2, process_only_silent_mutations
            )
            nm1_list.append(nm1_pair)
            nm2_list.append(nm2_pair)
            obs_list.append(obs_pair)
            if verbose:
                dt = perf_counter() - t0
                now = datetime.now()
                print(
                    f"[{now:%Y-%m-%d %H:%M:%S}] Finished sample #{i} after {dt:.2f} s ({dt / 60:.2f} m, {dt / 3600:.2f} h)"
                )
        return nm1_list, nm2_list, obs_list

    # Process samples in parallel
    futures = [
        client.submit(
            _process_one_pair,
            seq_list1,
            seq_list2,
            idx1,
            idx2,
            process_only_silent_mutations,
            pure=False,
        )
        for (idx1, idx2) in idx_pairs
    ]

    # Gather preserving submission order
    results = client.gather(futures)

    for i, (nm1_pair, nm2_pair, obs_pair) in enumerate(results):
        nm1_list.append(nm1_pair)
        nm2_list.append(nm2_pair)
        obs_list.append(obs_pair)

    return nm1_list, nm2_list, obs_list


def compute_empirical_pvalues_for_observed_vs_null_model_ratio(
    observed_matrices, sample_matrices, test_significance_of="direction"
):
    """Compute empirical p-values for observed-to-null-model signed ratios.

    Args:
        observed_matrices: dict of DataFrames (one per AA) with observed vs null-model ratios
        sample_matrices: list of dicts of DataFrames (same keys) from the bootstrap samples
        test_significance_of: str of "direction" to test significane using the
            sign-flip count (how often does the sign flip?) or "magnitude" to test
            one-sided magnitude significane (given a null distribution of signed‐ratios,
            how often do I see a value at least as large (if obs > 0) or as small
            (if obs < 0) as I observed?).
        Note: for "direction", sample_matrices expected to be list of matrices of
            observed_vs_null_model and for "magnitude", sample_matrices expected to be
            list of matrices of null_model_vs_null_model

    Returns:
        dict of DataFrames of empirical p-values
    """
    pvalues_dict = {}
    for aa, observed_df in observed_matrices.items():
        # Collect the sample DataFrames for this AA
        sample_dfs = [sm[aa] for sm in sample_matrices]
        # Prepare an empty DataFrame of the same shape
        pval_df = pd.DataFrame(
            index=observed_df.index, columns=observed_df.columns, dtype=float
        )
        # Iterate over all codon‐pairs
        for i in observed_df.index:
            for j in observed_df.columns:
                obs = observed_df.loc[i, j]
                if pd.isna(obs):
                    pval_df.loc[i, j] = np.nan
                    continue
                # Gather all the samples for this cell
                vals = np.array([df.loc[i, j] for df in sample_dfs])
                vals = vals[~np.isnan(vals)]
                if vals.size == 0:
                    pval_df.loc[i, j] = np.nan
                    continue
                if obs == 0:
                    pval_df.loc[i, j] = np.nan
                    continue
                if test_significance_of == "direction":
                    if obs > 0:
                        flips = np.sum(vals <= 0)
                    else:
                        flips = np.sum(vals >= 0)
                    p = flips / vals.size
                elif test_significance_of == "magnitude":
                    if obs > 0:
                        p = np.sum(vals >= obs) / vals.size
                    else:
                        p = np.sum(vals <= obs) / vals.size
                else:
                    raise ValueError
                pval_df.loc[i, j] = p
        pvalues_dict[aa] = pval_df
    return pvalues_dict


def plot_empirical_pvalues_heatmaps(pvalues_dict, num_sample_pairs, annotate):
    """Plot a grid of heatmaps for empirical p‐values and return the Figure."""
    return plot_transformation_matrices(
        pvalues_dict,
        method="as is",
        num_sample_pairs=num_sample_pairs,
        annotate=annotate,
    )


def plot_transformation_matrices(
    mutation_data,
    method="normalized_by_row_codons",
    null_model=None,
    display_null_model_instead=False,
    display_ratios_instead=False,
    num_sample_pairs=None,
    annotate=True,
    show_plot=True,
):
    """Plot transformation matrices for amino acids based on the chosen method.

    Methods:
        1. normalized_by_row_codons: Mutation Probabilities (Row-wise)
            Formula:
                P(i->j) = mutations_from_codon_i_to_j
                         ------------------------------------
                         ∑_{k ≠ i} mutations_from_codon_i_to_k
            Interpretation:
                - Considers only cases where a mutation occurs (excludes diagonal i = j).
                - Each row sums to 1, representing the probability distribution over mutation targets.
            For this method another parameter can be used: null_model where we compare
            the transformation probabilies of nucleotides.
            And also display_null_model_instead parameter to see the heat map of the
            null model instead, and display_ratios_instead to see the heat map of a
            specific ratio between the observed data and the null model data. If
            null_model is a pair of null models than the ratio will between the first
            null model and the second null model in that pair (and not the observed).

        2. normalized_by_total_codons (in amino acid): Mutation Probabilities (Total)
            Formula:
                P(i->j) = mutations_from_codon_i_to_j
                         ------------------------------------
                         ∑_{k ≠ i} all_mutations
            Interpretation:
                - Considers only cases where a mutation occurs (excludes diagonal k = i).
                - Entire cells sum to 1, representing the probability distribution over mutation targets.

    Additional:
        - Verifies that no input matrix contains negative values.
        - Uses a shared colorbar across all heatmaps.
        - Returns also the heatmap values if display_ratios_instead is True, to be able to compute p-values.
    """
    syn_mutation_matrices = copy.deepcopy(mutation_data)
    # Verify no negative counts
    for aa, df in syn_mutation_matrices.items():
        if (df.values < 0).any():
            raise ValueError(f"Negative values found in matrix for amino acid '{aa}'")

    # Prepare the null model if needed
    if method == "normalized_by_row_codons":
        # Group codons by amino acid, excluding stop codons
        aa_to_codons = {}
        for codon, aa in dna_tables.CODON_2_AA.items():
            if aa == "*":
                continue
            aa_to_codons.setdefault(aa, []).append(codon)

        # Enforce lexicographic order within each amino acid group
        for aa, codons in aa_to_codons.items():
            codons.sort()

        # Enforce the same codon order on the input matrices
        for aa, codons in aa_to_codons.items():
            if aa in syn_mutation_matrices:
                syn_mutation_matrices[aa] = syn_mutation_matrices[aa].reindex(
                    index=codons,
                    columns=codons,
                )

        def build_null(m):
            # Convert nucleotide counts to probabilities
            if len(m) == 1:  # Single dict
                syn_nt_probs = {
                    "prob_df": m["counts_df"].div(m["counts_df"].sum(axis=1), axis=0)
                }
            elif len(m) == 3:  # A list of 3 dicts, each for different position in codon
                syn_nt_probs = [
                    {
                        "prob_df": m[i]["counts_df"].div(
                            m[i]["counts_df"].sum(axis=1), axis=0
                        )
                    }
                    for i in range(3)
                ]
            else:
                raise ValueError

            # Build codon x codon null model: product of nucleotide‐level probabilities
            mat = {}
            for aa, codons in aa_to_codons.items():
                codon_df = pd.DataFrame(0.0, index=codons, columns=codons)
                for codon2 in codons:
                    for codon1 in codons:
                        prob = 1.0
                        if len(syn_nt_probs) == 1:
                            for pos in range(3):
                                prob *= syn_nt_probs["prob_df"].at[
                                    codon2[pos], codon1[pos]
                                ]
                        elif len(syn_nt_probs) == 3:
                            for pos in range(3):
                                prob *= syn_nt_probs[pos]["prob_df"].at[
                                    codon2[pos], codon1[pos]
                                ]
                        else:
                            raise ValueError
                        codon_df.at[codon2, codon1] = prob

                # Force diagonal to zero and normalize each row to sum to 1
                np.fill_diagonal(codon_df.values, 0)
                codon_df = codon_df.div(codon_df.sum(axis=1), axis=0)
                mat[aa] = codon_df

            return mat

        # Handle single or paired null models
        if isinstance(null_model, (list, tuple)) and len(null_model) == 2:
            # Build both null models
            syn_mutation_matrix_null_model = [
                build_null(null_model[0]),
                build_null(null_model[1]),
            ]
        else:
            # Single null model
            syn_mutation_matrix_null_model = build_null(null_model)

        if display_null_model_instead:
            assert display_ratios_instead == False
            assert method == "normalized_by_row_codons"
            syn_mutation_matrices = syn_mutation_matrix_null_model

        if display_ratios_instead:
            assert display_null_model_instead == False
            assert method == "normalized_by_row_codons"

            # Handle the case of paired null models
            if isinstance(null_model, (list, tuple)) and len(null_model) == 2:
                # Use the first null model in place of observed data and the second as the null model
                syn_mutation_matrices = syn_mutation_matrix_null_model[0]
                syn_mutation_matrix_null_model = syn_mutation_matrix_null_model[1]

            for aa, df in syn_mutation_matrices.items():
                # Raises AssertionError if any of index or columns differ
                pd.testing.assert_index_equal(
                    df.index, syn_mutation_matrix_null_model[aa].index, obj="index"
                )
                pd.testing.assert_index_equal(
                    df.columns,
                    syn_mutation_matrix_null_model[aa].columns,
                    obj="columns",
                )

                if not (isinstance(null_model, (list, tuple)) and len(null_model) == 2):
                    # Force diagonal to zero and normalize each row to sum to 1
                    np.fill_diagonal(df.values, 0)
                    df = df.div(df.sum(axis=1), axis=0)
                    syn_mutation_matrices[aa] = df

                # Get the null‐model DataFrame
                null_df = syn_mutation_matrix_null_model[aa]

                # Compute element‐wise ratio = max(x/y, y/x), where x is a cell in df and y is a cell in null_df
                ratio = np.maximum(
                    df.values / null_df.values, null_df.values / df.values
                )

                # Compute element‐wise sign = +1 if x > y, -1 if x < y, 0 if equal
                sign = np.sign(df.values - null_df.values)

                # Build signed–ratio DataFrame
                signed_ratio = pd.DataFrame(
                    ratio * sign, index=df.index, columns=df.columns
                )

                # Replace original with signed ratio
                syn_mutation_matrices[aa] = signed_ratio

    # Collect matrices and codon labels
    aa_list = sorted(
        syn_mutation_matrices.keys(),
        key=lambda aa: dna_tables.AA_2_NAME[aa],  # Sort by 3-letter name
    )
    mats, codon_lists = [], []
    for aa in aa_list:
        df = syn_mutation_matrices[aa]
        codons = df.index.tolist()
        mat = df.values.astype(float)
        totals = mat.sum(axis=1)

        # Apply selected method
        if method == "normalized_by_row_codons":
            if (
                not display_null_model_instead and not display_ratios_instead
            ):  # For these it was already applied
                for r in range(len(codons)):
                    excl = totals[r] - mat[r, r]
                    mat[r, :] /= excl
                    mat[r, r] = 0
        elif method == "normalized_by_total_codons":
            total_offdiag = mat.sum() - np.trace(mat)
            mat /= total_offdiag
            mat[np.diag_indices_from(mat)] = 0
        elif method == "counts" or method == "as is":
            pass
        else:
            raise ValueError(
                "Method must be 'normalized_by_row_codons', 'normalized_by_total_codons', 'counts', or 'as is'"
            )

        mats.append(mat)
        codon_lists.append(codons)

    if not show_plot:
        if display_ratios_instead:
            return None, syn_mutation_matrices
        else:
            return None

    # Determine global color limits
    if (
        method in ("normalized_by_row_codons", "normalized_by_total_codons")
        and not display_ratios_instead
    ):
        vmin, vmax = 0, 1
    elif method == "normalized_by_row_codons" and display_ratios_instead:
        # Flatten out only the finite entries from all mats
        all_finite = np.hstack(
            [m[np.isfinite(m)].ravel() for m in mats if np.isfinite(m).any()]
        )

        vmin, vmax = all_finite.min(), all_finite.max()

        # Get 20/80 percentiles and make them symmetric around zero
        p_low, p_high = np.nanpercentile(all_finite, [20, 80])
        vlim = max(abs(p_low), abs(p_high))
        vmin, vmax = -vlim, +vlim

    elif method == "as is":
        vmin = 0
        vmax = 1
    else:  # counts
        global_max = max(np.max(m) for m in mats)
        vmin = 0
        vmax = global_max if global_max > 0 else 1

    # Figure layout with shared colorbar
    if annotate:
        cols = 5
        _fig_w = FIG_FULL_WIDTH
        _fig_h = FIG_MAX_HEIGHT
        wspace = 0.35
    else:
        cols = 10
        _fig_w = FIG_FULL_WIDTH + 1.5
        _fig_h = FIG_MAX_HEIGHT / 3
        wspace = 0.6

    rows = int(np.ceil(len(aa_list) / cols))
    fig_width = _fig_w - MATPLOTLIB_PAD_INCHES
    fig_height = _fig_h - MATPLOTLIB_PAD_INCHES
    fig = plt.figure(figsize=(fig_width, fig_height))
    gs = gridspec.GridSpec(
        rows, cols + 1, width_ratios=[1] * cols + [0.05], wspace=wspace
    )
    # Reserve the last column of the grid for the shared colorbar
    cbar_ax = fig.add_subplot(gs[:, -1])

    # Plot each heatmap, only the first draws the shared colorbar
    if method in ("as is", "counts") or not display_ratios_instead:
        cmap = "cividis"
    else:
        cmap = ListedColormap(
            sns.color_palette("Blues_r", 128)[5:] + sns.color_palette("Reds", 128)[5:]
        )

    small_thresh = 0.005
    medium_thresh = 100
    big_thresh = 1000

    def format_val(v):
        if v == 0:
            return f"{v:.2f}"
        if abs(v) < small_thresh:
            return ""  # No label, rely on color
        if abs(v) < medium_thresh:
            return f"{v:.2f}"
        if abs(v) < big_thresh:
            return f"{v:.0f}"
        # Compute exponent for big_thresh
        exp = round(math.log10(big_thresh))
        if v >= big_thresh:
            return f"≥$10^{exp}$"
        elif v <= -big_thresh:
            return f"≤$-10^{exp}$"
        raise ValueError

    def format_pval(p, num_samples):
        min_pval = 1 / num_samples
        if p == 0:
            return f"<{min_pval:.2f}"
        else:
            return f"{p:.2f}"

    for idx, (aa, mat, codons) in enumerate(zip(aa_list, mats, codon_lists)):
        r, c = divmod(idx, cols)
        ax = fig.add_subplot(gs[r, c])
        ylabels = codons

        if annotate:
            annot = np.empty_like(mat, dtype=object)
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    if method != "counts" and i == j:  # Remove the diagonal
                        annot[i, j] = ""
                    elif method == "as is":
                        annot[i, j] = format_pval(mat[i, j], num_sample_pairs)
                    else:
                        annot[i, j] = format_val(mat[i, j])
        else:
            annot = None

        sns.heatmap(
            mat,
            ax=ax,
            vmin=vmin,
            vmax=vmax,
            cmap=cmap,
            cbar=(idx == 0),  # Only the first heatmap gets a colorbar
            cbar_ax=(cbar_ax if idx == 0 else None),
            xticklabels=codons,
            yticklabels=ylabels,
            square=True,
            annot=(
                True
                if (method == "as is" and annotate is False)
                else (
                    False
                    if annotate is False
                    else (annot if method != "counts" else True)
                )
            ),
            fmt=",.0f" if method == "counts" else "",  # Strings already in annot
            center=0 if display_ratios_instead else None,
        )
        ax.set_title(dna_tables.AA_2_NAME[aa], fontsize=10, pad=5)
        ax.tick_params(axis="x", labelrotation=45)
        ax.tick_params(axis="y", labelrotation=0)

        if method == "as is":
            # Highlight significant cells and use "*" when numeric p-values are hidden
            sig_level = 0.05
            for text in ax.texts:
                if not text.get_text():
                    continue
                x, y = text.get_position()
                val = mat[int(y), int(x)]
                if val <= sig_level:
                    if annotate:
                        text.set_color("white")  # Significant
                    else:
                        text.set_text("*")  # Replace numeric value with *
                        text.set_color("white")  # Significant
                else:
                    if annotate:
                        text.set_color("black")  # Non-significant
                    else:
                        text.set_text("")  # Hide non-significant cells

    # Remove empty subplots if any
    total_axes = rows * cols
    for empty_idx in range(len(aa_list), total_axes):
        r, c = divmod(empty_idx, cols)
        fig.add_subplot(gs[r, c]).axis("off")

    scale_left_right = 0.4  # Larger --> wider
    scale_top_bottom = -0.3  # Larger --> shorter
    plt.subplots_adjust(
        left=(1 - scale_left_right) * fig.subplotpars.left,
        right=(1 + scale_left_right) * fig.subplotpars.right,
        top=(1 - scale_top_bottom) * fig.subplotpars.top,
        bottom=(1 + scale_top_bottom) * fig.subplotpars.bottom,
    )
    plt.tight_layout()
    plt.show()

    if display_ratios_instead:
        return fig, syn_mutation_matrices
    else:
        return fig


def visualize_codon_preference(df_codon_counts):
    """Given a dataframe with codon, aa, and frequency information,
    this function creates a table that lists each amino acid along with its
    codons (with the preferred codon bolded). The preferred codon is the one
    with the maximum 'frequency_in_aa_normalized_by_max' value (CAI weight).
    """
    # Define the wanted codon order for each amino acid
    codon_order = {
        "A": ["GCT", "GCC", "GCA", "GCG"],
        "R": ["CGT", "CGC", "CGA", "CGG", "AGA", "AGG"],
        "N": ["AAT", "AAC"],
        "D": ["GAT", "GAC"],
        "C": ["TGT", "TGC"],
        "Q": ["CAA", "CAG"],
        "E": ["GAA", "GAG"],
        "G": ["GGT", "GGC", "GGA", "GGG"],
        "H": ["CAT", "CAC"],
        "I": ["ATT", "ATC", "ATA"],
        "L": ["CTT", "CTC", "CTA", "CTG", "TTA", "TTG"],
        "K": ["AAA", "AAG"],
        "M": ["ATG"],
        "F": ["TTT", "TTC"],
        "P": ["CCT", "CCC", "CCA", "CCG"],
        "S": ["TCT", "TCC", "TCA", "TCG", "AGT", "AGC"],
        "T": ["ACT", "ACC", "ACA", "ACG"],
        "W": ["TGG"],
        "Y": ["TAT", "TAC"],
        "V": ["GTT", "GTC", "GTA", "GTG"],
    }

    # Determine the preferred codon for each amino acid
    preferred_codons = {}
    for aa, group in df_codon_counts.groupby("aa"):
        if aa == "*":
            continue  # Skip stop codons if exist
        # Get the row index with the maximum normalized frequency for that amino acid
        idx = group["frequency_in_aa_normalized_by_max"].idxmax()
        preferred_codons[aa] = group.loc[idx, "codon"]

    # Build a new dataframe for the output table
    rows = []
    for aa, codons in codon_order.items():
        if aa in preferred_codons:  # Ensuring that this amino acid is in the data
            codons_list = []
            for codon in codons:
                assert dna_tables.CODON_2_AA[codon] == aa
                if codon == preferred_codons[aa]:
                    # Bold the preferred codon using markdown formatting
                    codons_list.append(f"**{codon}**")
                else:
                    codons_list.append(codon)
            # Join the codons into a comma-separated string
            codons_str = ", ".join(codons_list)
            rows.append(
                {
                    "Amino acid": f"{dna_tables.AA_2_NAME[aa]} ({aa})",
                    "Codons": codons_str,
                }
            )

    df_preferred_codons = pd.DataFrame(rows)

    # Convert the dataframe to a markdown table and display it
    markdown_table = df_preferred_codons.to_markdown(index=False)
    display(Markdown(markdown_table))
