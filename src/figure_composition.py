import base64
import re
import string
from pathlib import Path

import cairosvg
import svgutils.compose as sgc
import svgutils.transform as sgt
from IPython.display import HTML, display

from src import config

PROJECT_DIR = config.PROJECT_DIR
REPORTS_DIR = config.REPORTS_DIR


def get_svg_dimensions(svg_path):
    svg = sgt.fromfile(svg_path)
    width = svg.width
    height = svg.height
    return width, height


def extract_numeric_dimension(dimension):
    # Regular expression to match a floating point number or an integer
    match = re.match(r"([0-9]*\.?[0-9]+)", dimension)
    if match:
        # Convert the matched string to a float, then to int if it's effectively an integer
        number = float(match.group(1))
        return int(number) if number.is_integer() else number
    else:
        return None


def get_specific_task_dir(task_with_placeholder):
    if "*" in task_with_placeholder:
        task_dir_path = Path(task_with_placeholder).parent
        task = Path(task_with_placeholder).name
        matching_dirs = list(task_dir_path.glob(task))
        # Expect exactly one matching task directory
        if len(matching_dirs) == 1:
            task_path = matching_dirs[0]
            return task_path
        else:
            print(
                "Expected exactly one directory to match the pattern, "
                f"but found {len(matching_dirs)}:\n{matching_dirs}"
            )
            return None
    else:
        return task_with_placeholder


def generate_svg_paths(
    task,
    data_type=None,
    chain=None,
    species=None,
    term_id=None,
    seed=None,
    sample_length=None,
    sequence_part=None,
    germline_part=None,
    criteria=None,
    vs="genome",
    without_none=False,
):
    if task == "4.0":
        task_path = f"{REPORTS_DIR}/{data_type}/{chain}/{species}/figures"
        if (vs == "germline" or vs == "antibodies") and (
            sample_length is not None
            and seed is not None
            and sequence_part is not None
            and germline_part is not None
        ):
            task_path1 = get_specific_task_dir(
                f"{task_path}/4-*.0-plot-antibody-vs-germline-codon-frequencies-sample_length={sample_length}-process_only_silent_mutations=True-sequence_part={sequence_part}-germline_part={germline_part}-seed={seed}"
            )
        else:
            task_path1 = f"{task_path}/4.0-plot-antibody-vs-{vs}-codon-frequencies"
        source = "antibodies"
        svg_files = {
            "a": f"{task_path1}/codon_frequencies/codon_frequency_{source}_vs_{vs}_pair_idx=0_without_legend.svg",
            "b": f"{task_path1}/codon_frequencies_in_aa/codon_frequency_in_aa_{source}_vs_{vs}_pair_idx=0_without_legend.svg",
            "c": f"{task_path1}/codon_frequencies_in_aa_normalized_by_max/codon_frequency_in_aa_normalized_by_max_{source}_vs_{vs}_pair_idx=0_without_legend.svg",
            "d": f"{task_path1}/aa_frequencies/aa_frequency_{source}_vs_{vs}_pair_idx=0_without_legend.svg",
            "e": f"{task_path1}/codon_frequencies_in_aa_normalized_by_max_lines_sorted/{source}_vs_{vs}_pair_idx=0.svg",
        }
    elif task == "4.0_1":
        task_path = f"{REPORTS_DIR}/{data_type}/{chain}/{species}/figures"
        if (vs == "germline" or vs == "antibodies") and (
            sample_length is not None
            and seed is not None
            and sequence_part is not None
            and germline_part is not None
        ):
            task_path1 = get_specific_task_dir(
                f"{task_path}/4-*.0-plot-antibody-vs-germline-codon-frequencies-sample_length={sample_length}-process_only_silent_mutations=True-sequence_part={sequence_part}-germline_part={germline_part}-seed={seed}"
            )
        else:
            raise ValueError
        svg_files = {
            "a": f"{task_path1}/codon_classification_alignment_in_frame_stats/barplot_codon_classification_stats_process_only_silent_mutations=True.svg",
            "b": f"{task_path1}/codon_classification_alignment_in_frame_stats/boxplot_codon_classification_stats_process_only_silent_mutations=True.svg",
        }
    elif task == "4.0_2_model1":
        task_path = f"{REPORTS_DIR}/{data_type}/{chain}/{species}/figures"
        if (vs == "germline" or vs == "antibodies") and (
            sample_length is not None
            and seed is not None
            and sequence_part is not None
            and germline_part is not None
        ):
            task_path1 = get_specific_task_dir(
                f"{task_path}/4-*.0-plot-antibody-vs-germline-codon-frequencies-sample_length={sample_length}-process_only_silent_mutations=True-sequence_part={sequence_part}-germline_part={germline_part}-seed={seed}"
            )
        else:
            raise ValueError
        svg_files = {
            "a": f"{task_path1}/codon_classification_alignment_in_frame_stats/transformation_matrices_normalized_process_only_silent_mutations=True_annotate=True.svg",
            "b": f"{task_path1}/codon_classification_alignment_in_frame_stats/transformation_matrices_normalized_null_model1_process_only_silent_mutations=True_annotate=True.svg",
        }
    elif task == "4.0_2_model2":
        task_path = f"{REPORTS_DIR}/{data_type}/{chain}/{species}/figures"
        if (vs == "germline" or vs == "antibodies") and (
            sample_length is not None
            and seed is not None
            and sequence_part is not None
            and germline_part is not None
        ):
            task_path1 = get_specific_task_dir(
                f"{task_path}/4-*.0-plot-antibody-vs-germline-codon-frequencies-sample_length={sample_length}-process_only_silent_mutations=True-sequence_part={sequence_part}-germline_part={germline_part}-seed={seed}"
            )
        else:
            raise ValueError
        svg_files = {
            "a": f"{task_path1}/codon_classification_alignment_in_frame_stats/transformation_matrices_normalized_null_model2_process_only_silent_mutations=True_annotate=True.svg",
        }
    elif task == "4.0_3_model1":
        task_path = f"{REPORTS_DIR}/{data_type}/{chain}/{species}/figures"
        if (vs == "germline" or vs == "antibodies") and (
            sample_length is not None
            and seed is not None
            and sequence_part is not None
            and germline_part is not None
        ):
            task_path1 = get_specific_task_dir(
                f"{task_path}/4-*.0-plot-antibody-vs-germline-codon-frequencies-sample_length={sample_length}-process_only_silent_mutations=True-sequence_part={sequence_part}-germline_part={germline_part}-seed={seed}"
            )
        else:
            raise ValueError
        svg_files = {
            "a": f"{task_path1}/codon_classification_alignment_in_frame_stats/transformation_matrices_normalized_observed_vs_null_model1_process_only_silent_mutations=True_annotate=True.svg",
            "b": f"{task_path1}/codon_classification_alignment_in_frame_stats/empirical_pvalues_for_observed_vs_null_model1_ratio_test_significance_of=magnitude_process_only_silent_mutations=True_sampling_method=semi_no_overlap_annotate=True.svg",
        }
    elif task == "4.0_3_model2":
        task_path = f"{REPORTS_DIR}/{data_type}/{chain}/{species}/figures"
        if (vs == "germline" or vs == "antibodies") and (
            sample_length is not None
            and seed is not None
            and sequence_part is not None
            and germline_part is not None
        ):
            task_path1 = get_specific_task_dir(
                f"{task_path}/4-*.0-plot-antibody-vs-germline-codon-frequencies-sample_length={sample_length}-process_only_silent_mutations=True-sequence_part={sequence_part}-germline_part={germline_part}-seed={seed}"
            )
        else:
            raise ValueError
        svg_files = {
            "a": f"{task_path1}/codon_classification_alignment_in_frame_stats/transformation_matrices_normalized_observed_vs_null_model2_process_only_silent_mutations=True_annotate=True.svg",
            "b": f"{task_path1}/codon_classification_alignment_in_frame_stats/empirical_pvalues_for_observed_vs_null_model2_ratio_test_significance_of=magnitude_process_only_silent_mutations=True_sampling_method=semi_no_overlap_annotate=True.svg",
        }
    elif task == "4.0_4":
        task_path = f"{REPORTS_DIR}/{data_type}/{chain}/{species}/figures"
        if (vs == "germline" or vs == "antibodies") and (
            sample_length is not None
            and seed is not None
            and sequence_part is not None
            and germline_part is not None
        ):
            task_path1 = get_specific_task_dir(
                f"{task_path}/4-*.0-plot-antibody-vs-germline-codon-frequencies-sample_length={sample_length}-process_only_silent_mutations=True-sequence_part={sequence_part}-germline_part={germline_part}-seed={seed}"
            )
        else:
            raise ValueError
        svg_files = {
            "a": f"{task_path1}/codon_classification_alignment_in_frame_stats/transformation_matrices_normalized_process_only_silent_mutations=True_annotate=False.svg",
            "b": f"{task_path1}/codon_classification_alignment_in_frame_stats/transformation_matrices_normalized_null_model1_process_only_silent_mutations=True_annotate=False.svg",
            "c": f"{task_path1}/codon_classification_alignment_in_frame_stats/empirical_pvalues_for_observed_vs_null_model1_ratio_test_significance_of=magnitude_process_only_silent_mutations=True_sampling_method=semi_no_overlap_annotate=False.svg",
        }
    elif task == "4.1":
        task_path1 = f"{REPORTS_DIR}/{data_type}/{chain}/{species}/figures/4.1-plot-antibody-codon-frequencies-by-{criteria}"
        task_path2 = get_specific_task_dir(
            f"{REPORTS_DIR}/{data_type}/{chain}/{species}/figures/5-*.0-plot-antibody-data-unit-clustering-by={criteria}"
        )
        svg_files = {
            "a": f"{task_path1}/codon_frequencies_distance_or_correlation_clustering/heatmap_codon_criteria={criteria}_variable=frequency_in_aa_normalized_by_max_distance_type=jsd.svg",
            "b": f"{task_path2}/codon_frequencies_distances_same_vs_different_criteria_values/jsd_distances_histogram_codon_criteria={criteria}_variable=frequency_in_aa_normalized_by_max.svg",
            "c": f"{task_path2}/codon_frequencies_distances_same_vs_different_criteria_values/jsd_distances_violin_codon_criteria={criteria}_variable=frequency_in_aa_normalized_by_max.svg",
        }
    elif task == "4.3":
        task_path = f"{REPORTS_DIR}/figures/4.3-plot-{species}-protein-family-{term_id}-vs-{vs}-codon-frequencies"
        source = "protein_family"
        svg_files = {
            "a": f"{task_path}/codon_frequencies/codon_frequency_{source}_vs_{vs}_pair_idx=0_without_legend.svg",
            "b": f"{task_path}/codon_frequencies_in_aa/codon_frequency_in_aa_{source}_vs_{vs}_pair_idx=0_without_legend.svg",
            "c": f"{task_path}/codon_frequencies_in_aa_normalized_by_max/codon_frequency_in_aa_normalized_by_max_{source}_vs_{vs}_pair_idx=0_without_legend.svg",
            "d": f"{task_path}/aa_frequencies/aa_frequency_{source}_vs_{vs}_pair_idx=0_without_legend.svg",
            "e": f"{task_path}/codon_frequencies_in_aa_normalized_by_max_lines_sorted/{source}_vs_{vs}_pair_idx=0.svg",
        }
        if term_id == "GO:0030234":
            task_path1 = f"{REPORTS_DIR}/{data_type}/{chain}/{species}/figures"
            task_path2 = f"{task_path1}/4.4-plot-aggregate-jsd-values"
            svg_files["f"] = f"{task_path2}/bar_plot_of_jsd_distances.svg"
            # We also add to this figure the ENC and DCBS panels
            seed = 1000
            task_path3 = get_specific_task_dir(
                f"{REPORTS_DIR}/{data_type}/{chain}/{species}/figures/6-*.0-plot-antibody-measure-vs-randomized-antibody-measure-measure=enc-seed={seed}"
            )
            task_path4 = get_specific_task_dir(
                f"{REPORTS_DIR}/{data_type}/{chain}/{species}/figures/6-*.0-plot-antibody-measure-vs-randomized-antibody-measure-measure=dcbs-seed={seed}"
            )
            svg_files["g"] = (
                f"{task_path3}/histogram_of_ENC_values_observed_vs_randomized.svg"
            )
            svg_files["h"] = (
                f"{task_path4}/histogram_of_DCBS_values_observed_vs_randomized.svg"
            )
    elif task == "5.0":
        if criteria not in ("disease", "vaccine"):
            raise ValueError("Unsupported criteria")
        task_path = get_specific_task_dir(
            f"{REPORTS_DIR}/{data_type}/{chain}/{species}/figures/5-*.0-plot-antibody-data-unit-clustering-by={criteria}"
        )
        without_none_str = "_without_none" if without_none else ""
        svg_files = {
            "a": f"{task_path}/codon_frequencies_clustering{without_none_str}/dim_reduction=umap_grid_2d_codon_criteria={criteria}_variable=frequency_in_aa_normalized_by_max.svg",
        }
    elif task == "5.0_1":
        if criteria not in ("disease", "vaccine"):
            raise ValueError("Unsupported criteria")
        task_path = get_specific_task_dir(
            f"{REPORTS_DIR}/{data_type}/{chain}/{species}/figures/5-*.0-plot-antibody-data-unit-clustering-by={criteria}"
        )
        without_none_str = "_without_none" if without_none else ""
        svg_files = {
            "a": f"{task_path}/codon_frequencies_clustering{without_none_str}/dbscan_dim_reduction=umap_2d_codon_criteria={criteria}_variable=frequency_in_aa_normalized_by_max.svg",
            "b": f"{task_path}/codon_frequencies_clustering{without_none_str}/enrichment_groupedby_clusters_dim_reduction=umap_grid_2d_codon_criteria={criteria}_variable=frequency_in_aa_normalized_by_max.svg",
            "c": f"{task_path}/codon_frequencies_clustering{without_none_str}/sankey_diagram_enrichment_groupedby_clusters_dim_reduction=umap_grid_2d_codon_criteria={criteria}_variable=frequency_in_aa_normalized_by_max.svg",
        }
    elif task == "5.0_2":
        if criteria not in ("disease", "vaccine"):
            raise ValueError("Unsupported criteria")
        task_path = get_specific_task_dir(
            f"{REPORTS_DIR}/{data_type}/{chain}/{species}/figures/5-*.0-plot-antibody-data-unit-clustering-by={criteria}"
        )
        without_none_str = "_without_none" if without_none else ""
        svg_files = {
            "a": f"{task_path}/codon_frequencies_clustering{without_none_str}/enrichment_dim_reduction=umap_grid_2d_codon_criteria={criteria}_variable=frequency_in_aa_normalized_by_max_p_value_star_format=False.svg",
        }
    elif task == "8.0":
        task_path_anarci_true = get_specific_task_dir(
            f"{REPORTS_DIR}/{data_type}/{chain}/{species}/figures/8-*.0-plot-antibody-codon-frequencies-along-positions-by-anarci-productive_complete_vdj=True-seed={seed}"
        )
        svg_files = {
            "a": f"{task_path_anarci_true}/codon_frequencies_heatmap_ordered/codon_criteria=frequency_in_aa_normalized_by_max_sources=region.svg",
            "b": f"{task_path_anarci_true}/codon_frequencies_distance_or_correlation_heatmap_with_pvalues/heatmap_codon_criteria=region_variable=frequency_in_aa_normalized_by_max_distance_type=jsd.svg",
            "c": f"{task_path_anarci_true}/ENC_values_aa_diversity_codon_count_across_windows_region=All.svg",
        }
    elif task == "8.0_1":
        task_path_anarci_true = get_specific_task_dir(
            f"{REPORTS_DIR}/{data_type}/{chain}/{species}/figures/8-*.0-plot-antibody-codon-frequencies-along-positions-by-anarci-productive_complete_vdj=True-seed={seed}"
        )
        svg_files = {
            "a": f"{task_path_anarci_true}/codon_frequencies_heatmap_ordered/codon_criteria=frequency_in_aa_normalized_by_max_sources=window position.svg",
        }
    elif task == "8.0_2":
        task_path_anarci_true = get_specific_task_dir(
            f"{REPORTS_DIR}/{data_type}/{chain}/{species}/figures/8-*.0-plot-antibody-codon-frequencies-along-positions-by-anarci-productive_complete_vdj=True-seed={seed}"
        )
        svg_files = {
            "a": f"{task_path_anarci_true}/codon_frequencies_in_aa_normalized_by_max/codon_frequency_in_aa_normalized_by_max_All_vs_FR1_vs_all_other_regions.svg",
        }
    else:
        raise ValueError("Unsupported task")

    return svg_files


def plot_figure(
    task,
    paper_figures_dir,
    data_type=None,
    chain=None,
    species=None,
    term_id=None,
    seed=None,
    sample_length=None,
    sequence_part=None,
    germline_part=None,
    criteria=None,
    figure_name="figure",
    vs="genome",
    layout=None,
    layout_mode="rows",
    col_widths=None,
    padding=0,
    x_gap=0,
    y_gap=0,
    label=True,
    label_offset_x=0,
    label_offset_y=10,
    scale=96 / 72,
    extra_width=0,
    extra_height=0,
    without_none=False,
    legend=False,
    legend_subfigure="a",
    legend_x=10,
    legend_y=10,
    show_download_links=False,
    debug=False,
):
    """Plot the figure, combine SVG panels, optionally add a legend, and export SVG, PNG, and PDF files.

    Args:
        task, data_type, chain, species, term_id, seed, sample_length, sequence_part, germline_part, criteria: Data-specific arguments for figure generation.
        paper_figures_dir (Path): Directory where the SVG, PNG, and PDF figures are saved.
        figure_name (str): The name of the saved figure.
        vs (str): Version or comparison parameter.
        layout (list): Custom layout of subfigures in rows and columns.
        layout_mode (str): Whether to arrange subfigures by rows or columns.
        col_widths (list): Relative widths of columns.
        padding (int): Padding around the figure.
        x_gap (int): Horizontal gap between subfigures.
        y_gap (int): Vertical gap between subfigures.
        label (bool): Whether to include panel labels.
        label_offset_x, label_offset_y (int): Offset for subfigure labels.
        scale (float): Scale factor for adjusting dimensions.
        extra_width, extra_height (int): Additional width and height adjustments.
        without_none (bool): Whether to use source figures generated with None values excluded.
        legend (bool): Whether to include a legend SVG.
        legend_subfigure (str): Subfigure identifier (e.g., 'a') for which the legend is located.
        legend_x, legend_y (float): Position coordinates for the legend in the combined figure.
        show_download_links (bool): Whether to display Jupyter Server download links.
        debug (bool): Whether to print detailed SVG dimensions and scaling information.
    """
    if layout is None:
        layout = [[1], [2], [3], [4]]

    svg_files = generate_svg_paths(
        task,
        data_type,
        chain,
        species,
        term_id,
        seed,
        sample_length,
        sequence_part,
        germline_part,
        criteria,
        vs,
        without_none,
    )

    if not svg_files:
        raise ValueError("No SVG files found for the given parameters.")

    # If subfigure labels are alphabetic (a, b, c, ...), map numeric indices to corresponding labels
    num_to_alpha = {i + 1: letter for i, letter in enumerate(string.ascii_lowercase)}

    # Map layout indices to corresponding alphabetic labels
    layout_with_alpha = [[num_to_alpha.get(idx, idx) for idx in row] for row in layout]

    if col_widths is None:
        col_widths = [
            [1] * len(row) for row in layout
        ]  # Default: equal width for all columns in a row

    subfig_widths = {}
    subfig_heights = {}
    scaled_svgs = {}

    svg_dpi = 90  # svgutils assumes 90 px per inch (PPI)
    matplotlib_dpi = 72  # matplotlib assumes 72 PPI

    # Load and scale SVGs
    for subfig_idx, svg_path in svg_files.items():
        if not Path(svg_path).exists():
            print(f"File not found: {svg_path}")
            continue

        # Load the SVG file
        svg = sgt.fromfile(svg_path)
        width, height = get_svg_dimensions(svg_path)

        numeric_width = extract_numeric_dimension(width)
        numeric_height = extract_numeric_dimension(height)

        if debug:
            # Compute the original size of the subfigure in pixels and inches (without scaling)
            original_width_in_inches_svg = numeric_width / svg_dpi
            original_height_in_inches_svg = numeric_height / svg_dpi
            original_width_in_inches_mpl = numeric_width / matplotlib_dpi
            original_height_in_inches_mpl = numeric_height / matplotlib_dpi

            # Print size in pixels and inches before scaling
            print(f"  Location: {svg_path}")
            print(
                f"  Original size in px (svgutils): {numeric_width}px x {numeric_height}px"
            )
            print(
                f"  Original size in inches (svgutils): {original_width_in_inches_svg:.4f}in x {original_height_in_inches_svg:.4f}in ({svg_dpi} DPI)"
            )
            print(
                f"  Original size in inches (matplotlib): {original_width_in_inches_mpl:.4f}in x {original_height_in_inches_mpl:.4f}in ({matplotlib_dpi} DPI)"
            )

            # Compute the scaling factor needed to match the size in matplotlib
            scale_to_match_mpl = svg_dpi / matplotlib_dpi
            print(
                f"  Scaling factor to match matplotlib DPI (72): {scale_to_match_mpl:.4f}"
            )

        different_scale_svg_path1 = "-plot-antibody-measure-vs-randomized-antibody-measure-measure=enc-seed=1000/histogram_of_ENC_values_observed_vs_randomized.svg"
        different_scale_svg_path2 = "-plot-antibody-measure-vs-randomized-antibody-measure-measure=dcbs-seed=1000/histogram_of_DCBS_values_observed_vs_randomized.svg"

        different_scales = {
            different_scale_svg_path1: 1.155,
            different_scale_svg_path2: 1.155,
        }

        panel_scale = scale
        for different_scale_svg_path_curr, special_scale in different_scales.items():
            if svg_path.endswith(different_scale_svg_path_curr):
                panel_scale = special_scale
                break

        # Now apply the requested scale factor
        scaled_width = numeric_width * panel_scale + extra_width
        scaled_height = numeric_height * panel_scale + extra_height

        # Scale SVG content
        svg_root = svg.getroot()
        if panel_scale != 1:
            svg_root.scale(panel_scale, panel_scale)
        scaled_svgs[subfig_idx] = svg_root

        subfig_widths[subfig_idx] = scaled_width
        subfig_heights[subfig_idx] = scaled_height

    # Validate the layout against the loaded SVG files
    for row in layout_with_alpha:
        for subfig_idx in row:
            if subfig_idx not in subfig_widths:
                print(f"Subfigure {subfig_idx} not found in generated SVG files.")

    # Calculate total figure width and height based on layout_mode
    total_height = 0
    total_width = 0
    row_widths = []
    col_heights = []

    if layout_mode == "rows":
        for row_idx, row in enumerate(layout_with_alpha):
            if not row:
                continue  # Skip if row is empty
            existing_row = [
                subfig_idx for subfig_idx in row if subfig_idx in subfig_widths
            ]
            if not existing_row:
                continue

            total_row_width = (
                sum(
                    subfig_widths[subfig_idx] * col_widths[row_idx][col_idx]
                    for col_idx, subfig_idx in enumerate(row)
                    if subfig_idx in subfig_widths
                )
                + (len(existing_row) - 1) * x_gap
            )

            row_height = max(subfig_heights[subfig_idx] for subfig_idx in existing_row)
            row_widths.append(total_row_width)
            total_height += row_height + y_gap
        total_height -= y_gap  # Remove last y_gap
        total_width = (
            max(row_widths) if row_widths else 0
        )  # The width is the maximum row width

    elif layout_mode == "columns":
        for col_idx, col in enumerate(layout_with_alpha):
            if not col:
                continue  # Skip if column is empty
            existing_col = [
                subfig_idx for subfig_idx in col if subfig_idx in subfig_heights
            ]
            if not existing_col:
                continue
            total_col_height = (
                sum(subfig_heights[subfig_idx] for subfig_idx in existing_col)
                + (len(existing_col) - 1) * y_gap
            )
            col_width = max(subfig_widths[subfig_idx] for subfig_idx in existing_col)
            col_heights.append(total_col_height)
            total_width += col_width + x_gap
        total_width -= x_gap  # Remove last x_gap
        total_height = (
            max(col_heights) if col_heights else 0
        )  # Use the maximum column height for total height
    else:
        raise ValueError(f"Unsupported layout mode: {layout_mode}")

    # Add padding
    total_height += 2 * padding
    total_width += 2 * padding

    if debug:
        # Print the overall size of the figure after scaling
        total_width_in_inches_mpl = total_width / 72
        total_height_in_inches_mpl = total_height / 72
        print(
            f"Total figure size after scaling (matplotlib): {total_width_in_inches_mpl:.4f}in x {total_height_in_inches_mpl:.4f}in (72 DPI)"
        )

        total_width_in_inches_svg = total_width / 90
        total_height_in_inches_svg = total_height / 90
        print(
            f"Total figure size after scaling (svgutils): {total_width_in_inches_svg:.4f}in x {total_height_in_inches_svg:.4f}in (90 DPI)"
        )

    # Create the panels and position them
    panels = []
    current_x = padding
    current_y = padding

    if layout_mode == "rows":
        for row_idx, row in enumerate(layout_with_alpha):
            existing_row = [
                subfig_idx for subfig_idx in row if subfig_idx in subfig_heights
            ]
            if not existing_row:
                continue
            row_height = max(subfig_heights[subfig_idx] for subfig_idx in existing_row)
            current_x = padding  # Reset x position for each new row
            for col_idx, subfig_idx in enumerate(row):
                if subfig_idx in scaled_svgs:
                    svg_root = scaled_svgs[subfig_idx]
                    fig_width = subfig_widths[subfig_idx] * col_widths[row_idx][col_idx]
                    svg_root.moveto(current_x, current_y)
                    panels.append(svg_root)

                    if label:
                        # Add a label for the subfigure
                        panel_label = sgt.TextElement(
                            current_x + label_offset_x,
                            current_y + label_offset_y,
                            str(subfig_idx),
                            size=10 * scale,
                            weight="bold",
                            font="Arial",
                        )
                        panels.append(panel_label)

                    current_x += fig_width + x_gap

            current_y += row_height + y_gap

    elif layout_mode == "columns":
        for col_idx, col in enumerate(layout_with_alpha):
            existing_col = [
                subfig_idx for subfig_idx in col if subfig_idx in subfig_widths
            ]
            if not existing_col:
                continue
            col_width = max(subfig_widths[subfig_idx] for subfig_idx in existing_col)
            current_y = padding  # Reset y position for each new column
            for row_idx, subfig_idx in enumerate(col):
                if subfig_idx in scaled_svgs:
                    svg_root = scaled_svgs[subfig_idx]
                    fig_height = subfig_heights[subfig_idx]
                    svg_root.moveto(current_x, current_y)
                    panels.append(svg_root)

                    if label:
                        # Add a label for the subfigure
                        panel_label = sgt.TextElement(
                            current_x + label_offset_x,
                            current_y + label_offset_y,
                            str(subfig_idx),
                            size=10 * scale,
                            weight="bold",
                            font="Arial",
                        )
                        panels.append(panel_label)

                    current_y += fig_height + y_gap

            current_x += col_width + x_gap

    # Load the legend if legend=True
    if legend:
        legend_path = None
        if legend_subfigure not in svg_files:
            print(
                f"Legend subfigure {legend_subfigure} not found in generated SVG files."
            )
        elif "_without_legend.svg" in svg_files[legend_subfigure]:
            legend_path = svg_files[legend_subfigure].replace(
                "_without_legend.svg", "_legend_only.svg"
            )
        else:
            legend_path = svg_files[legend_subfigure].replace(
                ".svg", "_legend_only.svg"
            )
        if legend_path is not None and Path(legend_path).exists():
            legend_svg = sgc.SVG(legend_path).scale(scale).move(legend_x, legend_y)
            panels.append(legend_svg)
        elif legend_path is not None:
            print(f"Legend SVG not found at {legend_path}")

    # Create the final figure with the calculated dimensions
    if total_width == 0 or total_height == 0 or not panels:
        print(
            "Skipping figure export: combined figure has no valid size "
            f"(width={total_width}, height={total_height}, panels={len(panels)})."
        )
        return
    fig = sgc.Figure(f"{total_width}px", f"{total_height}px", *panels)

    # Save the SVG
    combined_svg_path = paper_figures_dir / f"{figure_name}.svg"
    fig.save(combined_svg_path)

    # Convert the SVG to PNG and PDF
    combined_png_path = paper_figures_dir / f"{figure_name}.png"
    combined_pdf_path = paper_figures_dir / f"{figure_name}.pdf"

    cairosvg.svg2png(url=str(combined_svg_path), write_to=str(combined_png_path))
    cairosvg.svg2pdf(url=str(combined_svg_path), write_to=str(combined_pdf_path))

    # Output some debug info
    if debug:
        width, height = get_svg_dimensions(combined_svg_path)
        numeric_width = extract_numeric_dimension(width)
        numeric_height = extract_numeric_dimension(height)
        print(
            f"Numeric SVG Dimensions: Width = {numeric_width}px, Height = {numeric_height}px"
        )

    # Display the SVG directly
    with open(combined_svg_path, "rb") as f:
        svg_b64 = base64.b64encode(f.read()).decode("utf-8")
    display(HTML(f'<img src="data:image/svg+xml;base64,{svg_b64}">'))

    # Report the saved figure
    print(f"Saved {figure_name} (SVG, PNG, PDF) to {paper_figures_dir}")

    # Optional download links for Jupyter Server
    if show_download_links:
        # Provide download links for SVG, PNG, and PDF
        for path in (combined_svg_path, combined_png_path, combined_pdf_path):
            display(
                HTML(
                    f'<a href="/files/{path.relative_to(PROJECT_DIR)}" '
                    f'target="_blank" download="{path.name}">'
                    f"Download {path.name}</a>"
                )
            )
