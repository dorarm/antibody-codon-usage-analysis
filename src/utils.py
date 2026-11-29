import bisect
import os
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from dask.distributed import Client, wait
from scipy.spatial.distance import cityblock, euclidean, jensenshannon
from scipy.special import kl_div
from scipy.stats import pearsonr, spearmanr

from src import dna_tables
from src.enc_modified import EffectiveNumberOfCodonsModified

SPECIES_TO_STR = {
    "mouse_C57BL/6": "mouse",
    "mouse_BALB/c": "mouse",
    "Kymouse": "mouse",
    "HIS-Mouse": "mouse",
    "mouse_RAG2-GFP/129Sve": "mouse",
    "mouse_Swiss-Webster": "mouse",
    "rat_SD": "rat",
}

CRITERIA_TO_COLUMN = {
    "species": "Species",
    "b_source": "BSource",
    "b_type": "BType",
    "isotype": "Isotype",
    "vaccine": "Vaccine",
    "disease": "Disease",
    "age": "Age",
    "dataset_name": "dataset_name",
    "longitudinal": "Longitudinal",
}

DISTANCE_TYPES = [
    "euclidean",
    "manhattan",
    "kl",
    "jsd",
    "pearson",
    "spearman",
]


def generate_random_row_indices(
    total_rows: int, num_samples: int, with_repetitions: bool = True
) -> list[int]:
    if with_repetitions:
        return random.choices(range(total_rows), k=num_samples)
    else:
        return random.sample(range(total_rows), num_samples)


def get_sampled_rows_indices(
    random_indices: list[int], num_rows_per_file: list[int]
) -> list[tuple[int, int]]:
    """Map each global sampled row index to: (file_index, row_index_within_that_file).

    Example:
        num_rows_per_file = [5, 3, 4]
        global rows are:
            file 0 -> rows 0..4 (global 0..4)
            file 1 -> rows 0..2 (global 5..7)
            file 2 -> rows 0..3 (global 8..11)

        global index 6 -> file 1, local row 1
    """
    offsets = [0]
    for n in num_rows_per_file:
        offsets.append(offsets[-1] + n)

    sampled_rows_indices = []
    for global_row_idx in random_indices:
        file_idx = bisect.bisect_right(offsets, global_row_idx) - 1
        row_idx_in_file = global_row_idx - offsets[file_idx]
        sampled_rows_indices.append((file_idx, row_idx_in_file))

    return sampled_rows_indices


def read_sampled_rows(
    file_path: str,
    row_indices: list[int],
    sample_positions: list[int],
) -> pd.DataFrame:
    """Read multiple rows from one file, and keep the original sample order."""
    table = ds.dataset(file_path).take(row_indices)
    sampled_rows_df = table.to_pandas()
    sampled_rows_df["file_path"] = file_path
    sampled_rows_df["row_index"] = row_indices
    sampled_rows_df["_sample_position"] = sample_positions
    return sampled_rows_df


def sample_rows_from_all_files(
    file_paths: list[str],
    num_rows_per_file: list[int],
    num_repetitions: int = 100,
    num_samples: int = 1000,
    random_seed_base: int = 0,
    client: Client | None = None,
) -> list[pd.DataFrame]:
    only_one_file = len(file_paths) == 1
    if only_one_file:
        file_df = pd.read_parquet(file_paths[0])
    else:
        assert len(file_paths) > 1

    total_rows = sum(num_rows_per_file)
    sampled_dfs = []

    for i in range(num_repetitions):
        random.seed(random_seed_base + i)  # Set the random seed for reproducibility
        random_row_indices = generate_random_row_indices(total_rows, num_samples)

        if only_one_file:
            sampled_df = file_df.iloc[random_row_indices].reset_index(drop=True).copy()
            sampled_df["file_path"] = file_paths[0]
            sampled_df["row_index"] = random_row_indices
            sampled_dfs.append(sampled_df)
            continue

        # Determine which file and row index correspond to each sampled row
        sampled_rows_indices = get_sampled_rows_indices(
            random_row_indices, num_rows_per_file
        )

        # Group sampled rows by file while preserving the original sampling order
        rows_per_file = defaultdict(list)
        positions_per_file = defaultdict(list)

        for sample_pos, (file_idx, row_idx) in enumerate(sampled_rows_indices):
            rows_per_file[file_idx].append(row_idx)
            positions_per_file[file_idx].append(sample_pos)

        if client is None:
            sampled_parts = []
            for file_idx, row_indices in rows_per_file.items():
                file_path = file_paths[file_idx]
                sampled_parts.append(
                    read_sampled_rows(
                        file_path=file_path,
                        row_indices=row_indices,
                        sample_positions=positions_per_file[file_idx],
                    )
                )
        else:
            futures = []
            for file_idx, row_indices in rows_per_file.items():
                file_path = file_paths[file_idx]
                futures.append(
                    client.submit(
                        read_sampled_rows,
                        file_path,
                        row_indices,
                        positions_per_file[file_idx],
                    )
                )

            wait(futures)
            sampled_parts = client.gather(futures)

        concatenated_df = pd.concat(sampled_parts, ignore_index=True)
        concatenated_df = (
            concatenated_df.sort_values("_sample_position")
            .drop(columns="_sample_position")
            .reset_index(drop=True)
        )
        sampled_dfs.append(concatenated_df)

    return sampled_dfs


def shuffle_and_sample(
    sampled_df1: pd.DataFrame,
    sampled_df2: pd.DataFrame,
    total_rows: int,
    num_samples: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    assert total_rows == len(sampled_df1)
    assert total_rows == num_samples
    if (
        "germline_in_frame" in sampled_df1.columns
        or "germline_in_frame" in sampled_df2.columns
    ):
        assert (
            "germline_in_frame" not in sampled_df1.columns
            and "germline_in_frame" in sampled_df2.columns
        )
        sampled_df_shuffled1 = sampled_df1.copy()
        sampled_df_shuffled2 = sampled_df2.copy()

        # Only swap between the column sequences exactly in half of the rows, randomly chosen
        # Randomly select half of the rows
        rows_to_swap = np.random.choice(
            sampled_df_shuffled1.index, size=total_rows // 2, replace=False
        )
        assert len(rows_to_swap) == total_rows // 2

        # Swap values in columns 'sequence_in_frame' and 'germline_in_frame' for the selected rows
        sequences_to_swap = sampled_df_shuffled1.loc[
            rows_to_swap, "sequence_in_frame"
        ].values
        sampled_df_shuffled1.loc[rows_to_swap, "sequence_in_frame"] = (
            sampled_df_shuffled2.loc[rows_to_swap, "germline_in_frame"].values
        )
        sampled_df_shuffled2.loc[rows_to_swap, "germline_in_frame"] = sequences_to_swap

        sequences_aa_to_swap = sampled_df_shuffled1.loc[
            rows_to_swap, "sequence_in_frame_aa"
        ].values
        sampled_df_shuffled1.loc[rows_to_swap, "sequence_in_frame_aa"] = (
            sampled_df_shuffled2.loc[rows_to_swap, "germline_in_frame_aa"].values
        )
        sampled_df_shuffled2.loc[rows_to_swap, "germline_in_frame_aa"] = (
            sequences_aa_to_swap
        )

        sampled_df_shuffled1 = sampled_df_shuffled1.rename(
            columns={"sequence_in_frame": "seq", "sequence_in_frame_aa": "seq_aa"}
        )
        sampled_df_shuffled2 = sampled_df_shuffled2.rename(
            columns={"germline_in_frame": "seq", "germline_in_frame_aa": "seq_aa"}
        )

    else:
        sampled_df_shuffled1 = sampled_df1.copy()
        sampled_df_shuffled1 = sampled_df_shuffled1.rename(
            columns={"sequence_in_frame": "seq", "sequence_in_frame_aa": "seq_aa"}
        )
        sampled_df_shuffled = pd.concat([sampled_df_shuffled1, sampled_df2])

        # Generate random row indices
        concat_total_rows = 2 * total_rows
        assert len(sampled_df_shuffled) == concat_total_rows
        random_row_indices = generate_random_row_indices(
            concat_total_rows, num_samples, with_repetitions=False
        )
        assert len(random_row_indices) == concat_total_rows // 2
        assert len(random_row_indices) == num_samples

        sampled_df_shuffled1 = sampled_df_shuffled.iloc[random_row_indices]
        sampled_df_shuffled2 = sampled_df_shuffled.iloc[
            list(set(range(concat_total_rows)) - set(random_row_indices))
        ]  # The indices here are the complement random_row_indices

    return sampled_df_shuffled1, sampled_df_shuffled2


def repeat_shuffle_and_sample(
    sampled_dfs1: list[pd.DataFrame],
    sampled_dfs1_columns: list[str],
    sampled_dfs2: list[pd.DataFrame],
    sampled_dfs2_columns: list[str],
    total_rows: int,
    num_repetitions: int,
    num_samples: int,
) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    sampled_dfs_shuffled1 = []
    sampled_dfs_shuffled2 = []

    for i in range(num_repetitions):
        random.seed(i)  # Set the random seed for reproducibility
        np.random.seed(i)  # Set the random seed for reproducibility
        shuffled1, shuffled2 = shuffle_and_sample(
            sampled_dfs1[0][sampled_dfs1_columns],
            sampled_dfs2[0][sampled_dfs2_columns],
            total_rows,
            num_samples,
        )
        sampled_dfs_shuffled1.append(shuffled1)
        sampled_dfs_shuffled2.append(shuffled2)

    return sampled_dfs_shuffled1, sampled_dfs_shuffled2


def remove_none_from_dict(dict_obj: dict) -> dict:
    return {key: value for key, value in dict_obj.items() if value is not None}


def process_codons_counter(counter: Counter) -> Counter:
    # Make sure that all codons are in the Counter
    all_codons = dna_tables.CODON_2_AA.keys()
    zero_counts = {codon: 0 for codon in all_codons}
    zero_counts.update(remove_none_from_dict(counter))
    processed_counter = zero_counts

    # Filter out codons with ambiguous nucleotides
    allowed_nucleotides = set("ACGTacgt")
    processed_counter = Counter(
        {
            codon: count
            for codon, count in processed_counter.items()
            if set(codon).issubset(allowed_nucleotides)
        }
    )

    return processed_counter


def convert_codons_counter_to_detailed_dataframe(counter: Counter) -> pd.DataFrame:
    # Convert the Counter to a pandas DataFrame
    df_codon_counts = pd.DataFrame(counter.items(), columns=["codon", "count"])
    total_number_of_codons = df_codon_counts["count"].sum()

    # Normalize
    df_codon_counts["frequency"] = df_codon_counts["count"] / total_number_of_codons

    df_codon_counts["aa"] = df_codon_counts["codon"].replace(dna_tables.CODON_2_AA)

    df_codon_counts["frequency_in_aa"] = df_codon_counts.groupby("aa")[
        "count"
    ].transform(lambda x: x / x.sum())

    df_codon_counts["frequency_in_aa_normalized_by_max"] = df_codon_counts.groupby(
        "aa"
    )["count"].transform(lambda x: x / x.max())

    df_codon_counts = df_codon_counts.sort_values(by="codon").reset_index(drop=True)

    return df_codon_counts


def process_codons_detailed_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    # Filter out codons with ambiguous nucleotides (keep only codons with 'A', 'C', 'G', or 'T')
    df = df[df["codon"].str.contains("^[ACGT]+$", case=False, na=False)]

    # Filter the stop codons
    df = (
        df[df["aa"] != "*"].reset_index(drop=True).copy()
    )  # Use .copy() to avoid SettingWithCopyWarning later on

    # Compute aa_degeneracy from CODON_2_AA
    aa_degeneracy = Counter(dna_tables.CODON_2_AA.values())

    # For each amino acid, check if its total count is zero and update frequencies if needed
    for aa, degeneracy in aa_degeneracy.items():
        codons_for_aa = [
            codon
            for codon, amino_acid in dna_tables.CODON_2_AA.items()
            if amino_acid == aa
        ]
        total_aa_count = df[df["codon"].isin(codons_for_aa)]["count"].sum()

        if total_aa_count == 0:
            uniform_frequency = 1 / degeneracy
            for codon in codons_for_aa:
                df.loc[df["codon"] == codon, "frequency_in_aa"] = uniform_frequency
                df.loc[df["codon"] == codon, "frequency_in_aa_normalized_by_max"] = (
                    1  # Set to 1 for uniform frequency
                )

    return df


def convert_processed_codons_detailed_dataframe_to_amino_acids_detailed_dataframe(
    df: pd.DataFrame,
) -> pd.DataFrame:
    df_aa = df.groupby("aa", as_index=False, observed=True)[
        ["codon", "count", "frequency"]
    ].sum()
    df_aa["codon"] = df_aa["codon"].apply(dna_tables.nt_seq2codon_seq_list)
    df_aa = df_aa.sort_values(by="aa")

    return df_aa


def compute_distance(
    x: pd.DataFrame | np.ndarray,
    y: pd.DataFrame | np.ndarray,
    criteria: str | None = None,
    distance_type: str = "euclidean",
) -> float:
    """Compute various distances between two vectors or DataFrame columns.

    Args:
        x: First data vector or DataFrame.
        y: Second data vector or DataFrame.
        criteria: Column name to use as the vector in DataFrame.
        distance_type: Type of distance to compute. Options: 'euclidean', 'manhattan',
            'kl', 'jsd', 'pearson', 'spearman'.

    Returns:
        The computed distance.
    """
    if criteria is None:
        vector1 = x
        vector2 = y
    else:
        vector1 = x[criteria]
        vector2 = y[criteria]

    if distance_type in ["kl", "jsd"]:
        # Convert to numpy arrays if they are not already
        vector1 = np.asarray(vector1)
        vector2 = np.asarray(vector2)

        # Normalize the vectors to make them probability distributions
        vector1 = vector1 / np.sum(vector1)
        vector2 = vector2 / np.sum(vector2)

    if distance_type == "euclidean":
        return euclidean(vector1, vector2)
    elif distance_type == "manhattan":
        return cityblock(vector1, vector2)
    elif distance_type == "kl":  # KL-distance (Kullback-Leibler Divergence)
        return np.sum(kl_div(vector1, vector2))
    elif distance_type == "jsd":  # Jensen–Shannon distance
        return jensenshannon(vector1, vector2, base=2)
    elif distance_type == "pearson":
        return pearsonr(vector1, vector2).statistic
    elif distance_type == "spearman":
        return spearmanr(vector1, vector2).statistic
    else:
        raise ValueError(
            "Invalid distance_type. Choose 'euclidean', 'manhattan', 'kl', 'jsd', 'pearson', or 'spearman'."
        )


def compute_distance_combinations(
    df_list: list[pd.DataFrame],
    labels: list[str],
    variable: str,
    criteria: str,
    distance_type: str,
    num_samples: int | None = None,
) -> pd.DataFrame:
    """Compute distances between data units, grouped by same and different labels of some criteria, for various distance types.

    Args:
        df_list: List of DataFrames with data units.
        labels: List of corresponding labels for each data unit.
        variable: The name of the variable column to use for distance calculation.
        criteria: The criteria name of the labels (e.g., 'disease', 'vaccine').
        distance_type: The type of distance to compute. Should be one of the distance types accepted by compute_distance function.
        num_samples: The number of random samples to take for distance calculation. If None, do not sample.

    Returns:
        DataFrame with distances and corresponding group (same/different criteria).
    """
    distances = []
    groups = []

    # Sample a subset of combinations
    indices = list(combinations(range(len(df_list)), 2))
    if num_samples is not None:
        indices = random.sample(indices, min(num_samples, len(indices)))

    for idx1, idx2 in indices:
        unit1 = df_list[idx1]
        unit2 = df_list[idx2]
        dist = compute_distance(
            unit1, unit2, criteria=variable, distance_type=distance_type
        )
        if labels[idx1] == labels[idx2]:
            groups.append(f"same {criteria}")
        else:
            groups.append(f"different {criteria}s")
        distances.append(dist)

    return pd.DataFrame(
        {
            "distance": distances,
            "group": groups,
            "label1": [labels[idx1] for idx1, idx2 in indices],
            "label2": [labels[idx2] for idx1, idx2 in indices],
        }
    )


def extract_criteria(file_path: str, position: str = "end") -> tuple[str, str | None]:
    if "=" in file_path:
        splitted_end_part = file_path.split("=")
        criteria_name = splitted_end_part[0].split("-")[-1]
        criteria_val = Path(splitted_end_part[1].replace(r"/", "_")).stem
        return criteria_name, criteria_val
    else:
        if position == "middle":
            return Path(file_path).stem.split("-")[2], None
        else:
            return Path(file_path).stem.split("-")[-1], None


def generate_source_combinations_dataframe(
    source_values: list[str], column_name: str = "sources"
) -> pd.DataFrame:
    # Generate pairs combinations
    pairs_combinations = list(combinations(range(len(source_values)), 2))

    # Create a DataFrame
    df_pairs_combinations = pd.DataFrame(
        {
            f"{column_name}_pair_idx": pairs_combinations,
            f"{column_name}_pair": list(combinations(source_values, 2)),
        }
    )

    return df_pairs_combinations


def standardize_longitudinal_value(value, treat_no_as_first_time_point=False):
    # Handle 'no'
    if (value == "no" or value == "None") and treat_no_as_first_time_point:
        return datetime(1000, 1, 1)  # Always be the first time point

    # Predefined base dates for specific terms to ensure order
    base_dates = {
        "peak": datetime(2000, 1, 1),
        "discharge": datetime(
            2000, 1, 2
        ),  # 2 instead of 1 to ensure it's sorted after 'peak'
        "Pre-Infection": datetime(2000, 1, 1),
        "Terminal-bleed": datetime(
            3000, 1, 1
        ),  # A far future date to ensure it's sorted last
    }

    # Check for predefined terms and return their base dates
    if value in base_dates:
        return base_dates[value]

    # Handle 'Year-YYYY' and 'Month-Year-YYYY'
    if "Year-" in value:
        parts = value.split("-")
        if len(parts) == 3:  # Format: 'Month-Year-YYYY'
            try:
                return datetime.strptime(value, "%b-Year-%Y")
            except ValueError:
                pass
        elif len(parts) == 2:  # Format: 'Year-YYYY' or 'Year-YY'
            try:
                year = int(parts[1])
                if year < 100:
                    year += 2000
                return datetime(year=year, month=1, day=1)
            except ValueError:
                pass

    # Handle 'Day-X', 'Week-X', 'Month-X' by using them as days
    match = re.match(r"(Day|Week|Month)-(\d+)", value)
    if match:
        unit, number = match.groups()
        number = int(number)
        if unit == "Week":
            number *= 7  # Convert weeks to days
        elif unit == "Month":
            number *= 30  # Approximate month to 30 days
        return datetime(2000, 1, 6) + timedelta(days=number)

    # Adjusted handling for specific ordering within 'Day-In-Space' and similar patterns
    space_match = re.match(r"(Day|Week|Month)-(After|Before|In)-Space-(\d+)", value)
    if space_match:
        unit, position, number = space_match.groups()
        number = int(number)

        base_date = datetime(2000, 1, 1)

        if position == "Before":
            # For 'Before' space, subtract the number directly to ensure chronological sorting
            return base_date - timedelta(days=number)
        elif position == "In":
            # For 'In' space, use the number as is, starting from the base_date
            return base_date + timedelta(days=number)
        elif position == "After":
            # For 'After' space, add the number to a large enough offset to ensure it's after 'In' space
            offset = 365 * 100  # 100 years worth of days as an offset
            return base_date + timedelta(days=offset + number)

    # Handle 'Visit-X', 'Vaccination-X', and 'Xmonth'
    visit_match = re.match(r"Visit-(\d+)", value)
    if visit_match:
        number = int(visit_match.group(1))
        return datetime(2000, 1, 8) + timedelta(days=number)

    vaccination_match = re.match(r"Vaccination-(\d+)", value)
    if vaccination_match:
        number = int(vaccination_match.group(1))
        return datetime(2000, 1, 9) + timedelta(days=number)

    month_match = re.match(r"(\d+)month", value, re.IGNORECASE)
    if month_match:
        number = int(month_match.group(1))
        return datetime(2000, 1, 10) + timedelta(days=number * 30)

    # Match the pattern for 'After'/'Before' with units and numeric values
    match = re.match(r"(After|Before)-(Week|Hour|Day)-(\d+)", value)
    if match:
        when, unit, number = match.groups()
        number = int(number)

        # Convert all units to days to have a consistent base
        if unit == "Week":
            days = number * 7  # 1 week = 7 days
        elif unit == "Day":
            days = number
        elif unit == "Hour":
            days = number / 24  # 1 day = 24 hours

        # Adjust the base date based on 'After' or 'Before'
        base_date = datetime(2000, 1, 1)  # Arbitrary base date
        if when == "After":
            return base_date + timedelta(days=days)
        elif when == "Before":
            return base_date - timedelta(days=days)

    # Handle 'Post-Infection-X-Months/Years', etc.
    match = re.match(r"Post-Infection-(\d+)-(Months|Years)", value)
    if match:
        number, unit = match.groups()
        number = int(number)
        if unit == "Years":
            number *= 12  # Convert years to months
        return datetime(2000, 1, 1) + timedelta(
            days=number * 30
        )  # Approximate month to 30 days

    # Handle the 'M<number>' format
    if value.startswith("M") and value[1:].isdigit():
        months = int(value[1:])
        return datetime(2000, 1, 1) + timedelta(
            days=months * 30
        )  # Approximate month to 30 days

    # Handle simple numeric values as days
    if value.isdigit():
        return datetime(2000, 1, 1) + timedelta(days=int(value))

    # If the value does not match any expected pattern, raise an error
    raise ValueError(f"Unexpected value format: {value}")


def calculate_dinucleotide_distribution(dna):
    return Counter(dna[i : i + 2] for i in range(len(dna) - 1))


def update_dinucleotides_match_indices(
    seq,
    dinucleotides_match_indices,
    dinucleotides_match_positions,
    match_idx,
    new_match_nucleotide,
):
    def set_match(dn, idx, value):
        # Keep the boolean cache and the positions cache in sync
        dinucleotides_match_indices[dn][idx] = value
        if value:
            dinucleotides_match_positions[dn].add(idx)
        else:
            dinucleotides_match_positions[dn].discard(idx)

    # Update surrounding dinucleotide match after swap
    # One nucleotide before the match
    if match_idx >= 2:
        # Get the original and new dinucleotides formed by the swap
        orig_dn = seq[match_idx - 2] + seq[match_idx]
        new_dn = seq[match_idx - 2] + new_match_nucleotide

        # Update the match indices for both original and new dinucleotides
        if ("-" in orig_dn or "N" in orig_dn) and ("-" in new_dn or "N" in new_dn):
            # Ignore gaps or 'N's
            pass
        elif "-" in orig_dn or "N" in orig_dn:
            set_match(new_dn, match_idx - 1, True)
        elif "-" in new_dn or "N" in new_dn:
            set_match(orig_dn, match_idx - 1, False)
        else:
            set_match(orig_dn, match_idx - 1, False)
            set_match(new_dn, match_idx - 1, True)

    # One nucleotide after the match
    if match_idx <= len(seq) - 3:
        # Get the original and new dinucleotides formed by the swap
        orig_dn = seq[match_idx] + seq[match_idx + 2]
        new_dn = new_match_nucleotide + seq[match_idx + 2]

        # Update the match indices for both original and new dinucleotides
        if ("-" in orig_dn or "N" in orig_dn) and ("-" in new_dn or "N" in new_dn):
            # Ignore gaps or 'N's
            pass
        elif "-" in orig_dn or "N" in orig_dn:
            set_match(new_dn, match_idx + 1, True)
        elif "-" in new_dn or "N" in new_dn:
            set_match(orig_dn, match_idx + 1, False)
        else:
            set_match(orig_dn, match_idx + 1, False)
            set_match(new_dn, match_idx + 1, True)


def shuffle_dinucleotides(
    seq: str,
    seq_aa: str,
    count_differences: bool = True,
    testing: bool = True,
    seed: int = 42,
):
    """Randomize the nucleotide sequence while preserving the dinucleotide distribution
    and the order and content of the amino acids.
    """
    rng = random.Random(seed)  # Set the seed for reproducibility

    len_seq = len(seq)
    seq_list = list(seq)

    # Define all possible dinucleotides
    nt = ["A", "C", "G", "T"]
    dinucleotides = [n1 + n2 for n1 in nt for n2 in nt]

    # Initialize a dictionary to hold boolean arrays for each dinucleotide
    dinucleotides_match_indices = {
        dn: np.zeros(len(seq), dtype=bool) for dn in dinucleotides
    }

    # Populate the boolean arrays based on match positions
    for i in range(1, len(seq) - 1):  # Ignore the first and last nucleotide for matches
        nuc = seq[i]
        # Extract the dinucleotide that 'surrounds' the current nucleotide
        surrounding_dn = seq[i - 1] + seq[i + 1]
        if "-" in nuc or "N" in nuc or "-" in surrounding_dn or "N" in surrounding_dn:
            # Ignore gaps or 'N's
            continue
        dinucleotides_match_indices[surrounding_dn][i] = True

    # Cache current matching positions for each dinucleotide to avoid rescanning with np.flatnonzero every loop
    dinucleotides_match_positions = {
        dn: set(np.flatnonzero(dinucleotides_match_indices[dn])) for dn in dinucleotides
    }

    # Parameters for swapping
    NUM_RAND_SWAPS = 10 * len_seq
    swaps_count = 0
    MAX_ITER = 1e9
    iter = 0

    while swaps_count <= NUM_RAND_SWAPS and iter < MAX_ITER:
        iter += 1
        # Choose a random dinucleotide
        choose_rand = rng.choice(dinucleotides)

        # Get the cached matching positions for the chosen dinucleotide
        matches = dinucleotides_match_positions[
            choose_rand
        ]  # Reuse cached match positions instead of rescanning the whole array

        if len(matches) < 2:
            continue  # Not enough matches for swapping

        # Randomly choose two indices to attempt a swap without changing the amino acid
        source_idx, target_idx = rng.sample(list(matches), 2)
        if abs(source_idx - target_idx) == 1:
            continue  # Too close to each other

        source_nt = seq_list[source_idx]
        target_nt = seq_list[target_idx]
        if source_nt == target_nt:
            continue  # No need to swap

        # Identify the codons that could be affected by the swap
        source_codon_start = source_idx - source_idx % 3
        target_codon_start = target_idx - target_idx % 3
        if source_codon_start == target_codon_start:
            continue  # Same codon
        source_codon = "".join(seq_list[source_codon_start : source_codon_start + 3])
        target_codon = "".join(seq_list[target_codon_start : target_codon_start + 3])

        if (
            "-" in source_codon
            or "N" in source_codon
            or "-" in target_codon
            or "N" in target_codon
        ):
            # Ignore gaps or 'N's
            continue

        # Calculate potential new codons after the swap
        new_source_codon = list(source_codon)
        new_target_codon = list(target_codon)
        new_source_codon[source_idx % 3], new_target_codon[target_idx % 3] = (
            target_codon[target_idx % 3],
            source_codon[source_idx % 3],
        )

        # Convert lists back to strings
        new_source_codon = "".join(new_source_codon)
        new_target_codon = "".join(new_target_codon)

        # Check if the amino acids remain unchanged
        if (
            dna_tables.CODON_2_AA[new_source_codon]
            == dna_tables.CODON_2_AA[source_codon]
            and dna_tables.CODON_2_AA[new_target_codon]
            == dna_tables.CODON_2_AA[target_codon]
        ):
            # Update the dinucleotides matches and perform the swap
            update_dinucleotides_match_indices(
                seq_list,
                dinucleotides_match_indices,
                dinucleotides_match_positions,
                source_idx,
                target_nt,
            )
            update_dinucleotides_match_indices(
                seq_list,
                dinucleotides_match_indices,
                dinucleotides_match_positions,
                target_idx,
                source_nt,
            )
            seq_list[source_idx], seq_list[target_idx] = (
                seq_list[target_idx],
                seq_list[source_idx],
            )
            swaps_count += 1

    # Check if the loop exited because it reached MAX_ITER without achieving the desired swaps_count
    if iter == MAX_ITER and swaps_count < NUM_RAND_SWAPS:
        raise RuntimeError(
            "Reached maximum number of iterations without achieving the desired number of swaps."
        )

    randomized_seq = "".join(seq_list)

    # Count number of differences
    num_differences = None
    if count_differences:
        num_differences = sum(
            1 for original, new in zip(seq, randomized_seq) if original != new
        )

    # Testing preservation of dinucleotide distribution and amino acid sequence
    if testing:
        original_distribution = calculate_dinucleotide_distribution(seq)
        randomized_distribution = calculate_dinucleotide_distribution(randomized_seq)
        assert original_distribution == randomized_distribution, (
            "Dinucleotide distribution altered."
        )

        randomized_aa_seq = dna_tables.nt_seq2aa_seq(randomized_seq)
        assert seq_aa == randomized_aa_seq, "Protein sequence altered."

    return randomized_seq, num_differences


def preprocess_sequences(seq_list, seq_aa_list=None):
    cleaned_seq_list = []
    cleaned_seq_aa_list = []  # Initialize as an empty list regardless, for simpler code logic

    allowed_nucleotides = set("ACGTacgt")
    for i, seq in enumerate(seq_list):
        # Initialize variables to hold cleaned sequences
        cleaned_seq = ""
        cleaned_aa = (
            ""  # Initialize an empty string for accumulating cleaned amino acids
        )

        # Iterate through codons in the nucleotide sequence
        for j in range(0, len(seq), 3):
            codon = seq[j : j + 3]
            # Check if codon is valid (not a gap and does not contain ambiguous nucleotides)
            if "-" not in codon and all(
                nucleotide in allowed_nucleotides for nucleotide in codon
            ):
                cleaned_seq += codon
                # If seq_aa_list is provided, update the amino acid sequence accordingly
                if seq_aa_list is not None:
                    cleaned_aa += seq_aa_list[i][j // 3]

        cleaned_seq_list.append(cleaned_seq)
        # Append the accumulated cleaned amino acids for this sequence, if seq_aa_list was provided
        if seq_aa_list is not None:
            cleaned_seq_aa_list.append(cleaned_aa)

    # Return based on whether seq_aa_list was provided
    if seq_aa_list is not None:
        return cleaned_seq_list, cleaned_seq_aa_list
    else:
        return cleaned_seq_list


def preprocess_sequence_germline_alignment_in_frame(sampled_sequences_dfs):
    """Preprocess the DataFrame by:
        1. Removing rows where the lengths of 'sequence_alignment_in_frame' and 'germline_alignment_in_frame' do not match.
        2. Removing rows where either alignment contains any gap sequence ('-') that does not start at a codon boundary or whose length is not a multiple of 3.
        3. Removing rows where the overall length of either alignment is not a multiple of 3.

    Args:
        sampled_sequences_dfs (pd.DataFrame): DataFrame containing the alignments.

    Returns:
        The DataFrame after filtering out rows with mismatches, invalid gap sequences, or overall lengths that are not multiples of 3.
    """

    def has_invalid_gap(seq):
        """Check if the sequence contains any contiguous gap sequence ('-') that is invalid.
        A gap is considered valid if it starts at a codon boundary (i.e. index % 3 == 0)
        and its length is a multiple of 3.

        Args:
            seq (str): The alignment sequence.

        Returns:
            True if an invalid gap sequence is found, otherwise False.
        """
        for match in re.finditer(r"-+", seq):
            start = match.start()
            gap_length = len(match.group())
            # If gap doesn't start at a codon boundary or its length isn't a multiple of 3, it's invalid
            if start % 3 != 0 or gap_length % 3 != 0:
                return True
        return False

    # Remove rows with mismatched in-frame alignment lengths (suspected as few cases so we just remove them)
    diff_len_rows = sampled_sequences_dfs[
        sampled_sequences_dfs["sequence_alignment_in_frame"].apply(len)
        != sampled_sequences_dfs["germline_alignment_in_frame"].apply(len)
    ]
    num_dropped_mismatch = diff_len_rows.shape[0]
    print(
        f"Number of dropped rows due to mismatched alignment lengths: {num_dropped_mismatch}"
    )
    sampled_sequences_dfs = sampled_sequences_dfs.drop(diff_len_rows.index)

    # Remove rows where either sequence in the alignment (the sequence or the germline) has invalid gap sequences (gaps not in multiples of 3).
    # It is important since otherwise the codons which we count are not really codons (since the gaps introduce frameshifts).
    invalid_gap_mask = sampled_sequences_dfs.apply(
        lambda row: (
            has_invalid_gap(row["sequence_alignment_in_frame"])
            or has_invalid_gap(row["germline_alignment_in_frame"])
        ),
        axis=1,
    )
    num_dropped_gaps = invalid_gap_mask.sum()
    print(f"Number of dropped rows due to invalid gap sequences: {num_dropped_gaps}")
    sampled_sequences_dfs = sampled_sequences_dfs[~invalid_gap_mask]

    # Remove rows where either alignment's overall length is not a multiple of 3
    invalid_length_mask = sampled_sequences_dfs.apply(
        lambda row: (
            (len(row["sequence_alignment_in_frame"]) % 3 != 0)
            or (len(row["germline_alignment_in_frame"]) % 3 != 0)
        ),
        axis=1,
    )
    num_dropped_length = invalid_length_mask.sum()
    print(f"Number of dropped rows due to invalid overall length: {num_dropped_length}")
    sampled_sequences_dfs = sampled_sequences_dfs[~invalid_length_mask]

    # Print the final count of remaining rows
    print(f"Remaining rows after processing: {len(sampled_sequences_dfs)}")

    return sampled_sequences_dfs


def split_sequences_by_matches_and_mismatches_in_germline_alignment(
    seq_list, germ_list, process_only_silent_mutations=False
):
    seq_list_matches = []
    seq_list_mismatches = []

    germ_list_matches = []
    germ_list_mismatches = []

    num_list_same_codons_in_percent = []

    for seq, germ in zip(seq_list, germ_list):
        # Initialize variables to hold the splitted sequences
        seq_matches = ""
        seq_mismatches = ""
        germ_matches = ""
        germ_mismatches = ""

        # Iterate through codons in the nucleotide sequences, split the sequences and compute statistics of codons
        len_seq = len(seq)
        assert len_seq == len(germ), (
            f"Length mismatch: len_seq is {len_seq} but len(germ) is {len(germ)}.\n"
            f"Full sequence:\n\t{seq}\nFull germline:\n\t{germ}"
        )
        len_seq_in_codons = len_seq // 3
        if (
            len_seq % 3 != 0
        ):  # Note: we expect the sequences to be in frame but since there can be gaps the length can be not a multiplication of 3
            # Thus we add 1 to the length since the last "codon" can be a partial codon but we still compare them as usual
            len_seq_in_codons = len_seq_in_codons + 1
        num_skipped_codons = 0
        num_same_codons = 0
        num_diff_codons = 0
        for j in range(0, len_seq, 3):
            seq_codon = seq[j : j + 3]
            germ_codon = germ[j : j + 3]

            # Check if the amino acids remain unchanged (if it is requested)
            if process_only_silent_mutations and (
                ("N" in seq_codon)
                or ("-" in seq_codon)
                or ("N" in germ_codon)
                or ("-" in germ_codon)
                or (
                    dna_tables.CODON_2_AA[seq_codon]
                    != dna_tables.CODON_2_AA[germ_codon]
                )
            ):
                num_skipped_codons = num_skipped_codons + 1
                continue

            # Check if the codons are the same or different and save them accordingly in the relevant list
            if seq_codon == germ_codon:  # Matches
                seq_matches += seq_codon
                germ_matches += germ_codon
                num_same_codons = num_same_codons + 1
            else:  # Mismatches
                seq_mismatches += seq_codon
                germ_mismatches += germ_codon
                num_diff_codons = num_diff_codons + 1

        assert (
            num_skipped_codons + num_same_codons + num_diff_codons == len_seq_in_codons
        )

        num_same_codons_in_percent = num_same_codons / len_seq_in_codons * 100

        seq_list_matches.append(seq_matches)
        seq_list_mismatches.append(seq_mismatches)

        germ_list_matches.append(germ_matches)
        germ_list_mismatches.append(germ_mismatches)

        num_list_same_codons_in_percent.append(num_same_codons_in_percent)

    assert seq_list_matches == germ_list_matches

    return (
        seq_list_matches,
        seq_list_mismatches,
        germ_list_matches,
        germ_list_mismatches,
        num_list_same_codons_in_percent,
    )


ALLOWED = set(
    "ACGTacgt-"
)  # Allowed symbols for nucleotides (case-insensitive) and for gaps


def is_gap(nucleotide):
    """Returns True if the nucleotide is a gap symbol ('-')."""
    return nucleotide == "-"


def has_ambiguous(codon):
    """Check if a codon contains any ambiguous nucleotide (i.e. a symbol not in ALLOWED).
    Returns True if at least one nucleotide is ambiguous.
    """
    return any(nuc not in ALLOWED for nuc in codon)


def classify_codon(codon1, codon2, sequence_name="sequence", reference_name="germline"):
    """Classify differences between two aligned codons (of equal length), using codon2 as the reference (named reference_name),
    and codon1 as the sequence (named sequence_name) of the alignment.
    Note: the order is important, we expect codon2 to be of the reference (for example germline) such that codon1 is the mutated codon, meaning mutation from codon2 to codon1 (codon2 -> codon1).

    Unambiguous nucleotides are A, C, G, T (case-insensitive), and '-' represents a gap.
    'N' and other nonstandard symbols are considered ambiguous.

    The classification is determined as follows:
        - If the codons are exactly identical:
            - "Match" if no gap appears.
            - "Match (has gaps)" if at least one gap (even if in both positions) is present.
        - If they differ:
            - If there are only substitutions (and no gap events), then:
                - "1 mutation" if there is exactly one substitution.
                - "X mutations" if there are multiple substitutions.
            - If gap events occur:
                - If there is at least one gap and no substitutions, then:
                    - "Deletion" if codon1 has a gap where codon2 has a nucleotide.
                    - "Insertion" if codon2 has a gap where codon1 has a nucleotide.
                    - "Mixed indels" if both types of gap events occur.
                - If both gap events and substitutions occur, then "Mixed indels and mutations".

    In all cases, if any gap is present (including positions where both nucleotides are gaps),
    a note " (has gaps)" is appended (when not already evident from the base classification).

    If ambiguous nucleotides are found, an additional note is appended:
        - " (ambiguous in {sequence_name} codon)" if found only in codon1,
        - " (ambiguous in {reference_name} codon)" if found only in codon2,
        - " (ambiguous in both codons)" if found in both.
    """
    # Check for ambiguous nucleotides.
    ambiguous1 = has_ambiguous(codon1)
    ambiguous2 = has_ambiguous(codon2)
    ambiguous_suffix = ""
    if ambiguous1 and ambiguous2:
        ambiguous_suffix = " (ambiguous in both codons)"
    elif ambiguous1:
        ambiguous_suffix = f" (ambiguous in {sequence_name} codon)"  # codon1
    elif ambiguous2:
        ambiguous_suffix = f" (ambiguous in {reference_name} codon)"  # codon2

    # Initialize counters.
    substitutions = 0
    gap_in_codon1 = (
        0  # Positions where codon1 is a gap and codon2 is not -> deletion in codon1
    )
    gap_in_codon2 = (
        0  # Positions where codon2 is a gap and codon1 is not -> insertion in codon1
    )
    gap_both = 0  # Positions where both codon1 and codon2 have a gap

    for n1, n2 in zip(codon1, codon2):
        if is_gap(n1) and is_gap(n2):
            gap_both += 1
        elif is_gap(n1) and not is_gap(n2):
            gap_in_codon1 += 1
        elif is_gap(n2) and not is_gap(n1):
            gap_in_codon2 += 1
        else:  # Neither is a gap
            if n1 != n2:
                substitutions += 1

    # Determine if any gap (of any kind) is present
    any_gap = gap_in_codon1 > 0 or gap_in_codon2 > 0 or gap_both > 0

    # If codon1 exactly equals codon2:
    if codon1 == codon2:
        base_class = "Match"
        if any_gap:
            base_class += " (has gaps)"
        return base_class + ambiguous_suffix

    # Not an exact match:
    # Case 1: Only substitutions (and no gaps at all)
    if substitutions > 0 and not any_gap:
        if substitutions == 1:
            return "1 mutation" + ambiguous_suffix
        else:
            return f"{substitutions} mutations" + ambiguous_suffix

    # Case 2: Both substitutions and gap events
    if substitutions > 0 and any_gap:
        return "Mixed indels and mutations" + ambiguous_suffix

    # Case 3: No substitutions but gap events occur
    if substitutions == 0 and any_gap:
        if gap_in_codon1 > 0 and gap_in_codon2 == 0:
            return (
                "1 deletion" if gap_in_codon1 == 1 else f"{gap_in_codon1} deletions"
            ) + ambiguous_suffix
        elif gap_in_codon2 > 0 and gap_in_codon1 == 0:
            return (
                "1 insertion" if gap_in_codon2 == 1 else f"{gap_in_codon2} insertions"
            ) + ambiguous_suffix
        elif gap_in_codon1 > 0 and gap_in_codon2 > 0:
            return "Mixed indels" + ambiguous_suffix
        else:
            # If only gap_both events occurred, the codons would be identical
            return "Match (has gaps)" + ambiguous_suffix

    return "Unclassified" + ambiguous_suffix


# Cache codon-pair classifications
# We uppercase sequences before lookup, so cache only needs uppercase symbols.
# Include N because N/n may appear in real sequence data.
_CODON_CLASSIFICATION_ALPHABET = "ACGTN-"

CODON_PAIR_CLASSIFICATION_CACHE = {}

for a1 in _CODON_CLASSIFICATION_ALPHABET:
    for b1 in _CODON_CLASSIFICATION_ALPHABET:
        for c1 in _CODON_CLASSIFICATION_ALPHABET:
            codon1 = a1 + b1 + c1

            for a2 in _CODON_CLASSIFICATION_ALPHABET:
                for b2 in _CODON_CLASSIFICATION_ALPHABET:
                    for c2 in _CODON_CLASSIFICATION_ALPHABET:
                        codon2 = a2 + b2 + c2
                        CODON_PAIR_CLASSIFICATION_CACHE[(codon1, codon2)] = (
                            classify_codon(codon1, codon2)
                        )


def process_sequences_list(
    seq_list1,
    seq_list2,
    process_only_silent_mutations=False,
    add_pseudocount=True,
    pseudocount=1.0,
):
    """Given two lists of aligned sequences (each with length a multiple of 3),
    process them codon-by-codon (using codons from seq_list2 as the reference - thus, germline sequences should be in the second list) and aggregate the classifications.
    Note: the order is important, we expect codon2 to be of the reference (for example germline) such that codon1 is the mutated codon, meaning mutation from codon2 to codon1 (codon2 -> codon1).

    For each sequence pair:
        - The codons are compared.
        - A Counter is built for the classifications for that pair.
        - The percentage of codons with each classification (per sequence pair) is computed.

    add_pseudocount is a Boolean flag. When True, adds pseudocount to every entry in the synonymous‐mutation and null‐model
        count matrices to eliminate zeros (prevents infinities in downstream ratio calculations).
    pseudocount is a Float. The constant value to add to each count when add_pseudocount is enabled.

    Additionally:
        - Builds and returns syn_mutation_matrices: for each amino acid (excluding stops),
            a DataFrame counting how often each synonymous codon substitution occurred.

    Returns a dictionary with the keys:
        - "overall_counts": a dict mapping each classification type to its total count across all pairs.
        - "per_sequence_percentages": a dict mapping each classification type to a list of percentages  -  (one percentage per sequence pair).
        - "syn_mutation_matrices": a dict mapping each amino acid to a codon×codon DataFrame of synonymous counts.
        - "syn_mutation_matrix_null_model1": a dict mapping a nucleotide×nucleotide DataFrame (just one globally, not for each amino acid) of synonymous codons counts.
        - "syn_mutation_matrix_null_model2": a list of 3 dicts mapping a nucleotide×nucleotide DataFrame (just one globally, not for each amino acid) of synonymous codons counts, like syn_mutation_matrix_null_model1, but 1 dict for each position in the codon.
    """
    if len(seq_list1) != len(seq_list2):
        raise ValueError("Both lists must have the same number of sequences.")

    # Group codons by amino acid (exclude stop codons)
    aa_to_codons = {}
    for codon, aa in dna_tables.CODON_2_AA.items():
        if aa == "*":
            continue
        aa_to_codons.setdefault(aa, []).append(codon)

    # Enforce lexicographic order within each amino acid group
    for aa, codons in aa_to_codons.items():
        codons.sort()

    # Initialize count matrices
    # Accumulate counts in cheap Python Counters first.
    # Convert to DataFrames only once at the end.
    syn_mutation_counter = {aa: Counter() for aa in aa_to_codons}

    null_model1_counter = Counter()
    null_model2_counter = [Counter(), Counter(), Counter()]

    overall_counts = Counter()
    per_seq_counters = []  # List of tuples: (Counter for this pair, total codons)

    for s1, s2 in zip(seq_list1, seq_list2):
        s1 = s1.upper()
        s2 = s2.upper()
        assert len(s1) == len(s2), (
            f"Length mismatch: len(s1) is {len(s1)} but len(s2) is {len(s2)}.\n"
            f"Full s1:\n\t{s1}\nFull s2:\n\t{s2}"
        )

        pair_counter = Counter()
        total_codons = len(s1) // 3

        for i in range(0, len(s1), 3):
            codon1 = s1[i : i + 3]
            codon2 = s2[i : i + 3]

            # Update synonymous mutation matrix
            aa1 = dna_tables.CODON_2_AA.get(codon1)
            aa2 = dna_tables.CODON_2_AA.get(codon2)

            if (
                aa1 and aa2 and aa1 == aa2 and aa1 != "*"
            ):  # Note: codon1 can be equal to codon2
                syn_mutation_counter[aa1][(codon2, codon1)] += (
                    1  # Note: the order is important, we expect codon2 to be of the reference (for example germline) such that codon1 is the mutated codon, meaning mutation from codon2 to codon1 (codon2 -> codon1)
                )
                for pos in range(3):
                    nt_from = codon2[pos]
                    nt_to = codon1[pos]
                    null_model1_counter[(nt_from, nt_to)] += 1
                    null_model2_counter[pos][(nt_from, nt_to)] += 1

            # Check if only silent mutations should be processed
            if process_only_silent_mutations and (
                ("N" in codon1)
                or ("-" in codon1)
                or ("N" in codon2)
                or ("-" in codon2)
                or (dna_tables.CODON_2_AA[codon1] != dna_tables.CODON_2_AA[codon2])
            ):
                continue

            classification = CODON_PAIR_CLASSIFICATION_CACHE.get(
                (codon1, codon2)
            )  # Note: the order is important, we expect codon2 to be of the reference (for example germline) such that codon1 is the mutated codon, meaning mutation from codon2 to codon1 (codon2 -> codon1)
            if classification is None:
                classification = classify_codon(codon1, codon2)

            pair_counter[classification] += 1
            overall_counts[classification] += 1

        per_seq_counters.append((pair_counter, total_codons))

    # Convert accumulated Counters to DataFrames once
    syn_mutation_matrices = {
        aa: pd.DataFrame(0, index=codons, columns=codons)
        for aa, codons in aa_to_codons.items()
    }

    for aa, counter in syn_mutation_counter.items():
        for (codon_from, codon_to), count in counter.items():
            syn_mutation_matrices[aa].at[codon_from, codon_to] = count

    syn_mutation_matrix_null_model1 = {
        "counts_df": pd.DataFrame(0, index=list("ACGT"), columns=list("ACGT"))
    }

    for (nt_from, nt_to), count in null_model1_counter.items():
        if nt_from in "ACGT" and nt_to in "ACGT":
            syn_mutation_matrix_null_model1["counts_df"].at[nt_from, nt_to] = count

    syn_mutation_matrix_null_model2 = [
        {"counts_df": pd.DataFrame(0, index=list("ACGT"), columns=list("ACGT"))},
        {"counts_df": pd.DataFrame(0, index=list("ACGT"), columns=list("ACGT"))},
        {"counts_df": pd.DataFrame(0, index=list("ACGT"), columns=list("ACGT"))},
    ]

    for pos in range(3):
        for (nt_from, nt_to), count in null_model2_counter[pos].items():
            if nt_from in "ACGT" and nt_to in "ACGT":
                syn_mutation_matrix_null_model2[pos]["counts_df"].at[nt_from, nt_to] = (
                    count
                )

    # Build per-sequence percentage dict
    all_classifications = set(overall_counts.keys())
    per_sequence_percentages = {cl: [] for cl in all_classifications}

    for pair_counter, total_codons in per_seq_counters:
        for cl in all_classifications:
            count = pair_counter.get(cl, 0)
            per_sequence_percentages[cl].append((count / total_codons) * 100)

    # Add pseudocounts to all count matrices if requested
    if add_pseudocount:
        for aa in syn_mutation_matrices:
            syn_mutation_matrices[aa] += pseudocount
        syn_mutation_matrix_null_model1["counts_df"] += pseudocount
        for pos in range(3):
            syn_mutation_matrix_null_model2[pos]["counts_df"] += pseudocount

    return {
        "overall_counts": dict(overall_counts),
        "per_sequence_percentages": per_sequence_percentages,
        "syn_mutation_matrices": syn_mutation_matrices,
        "syn_mutation_matrix_null_model1": syn_mutation_matrix_null_model1,
        "syn_mutation_matrix_null_model2": syn_mutation_matrix_null_model2,
    }


def calculate_enc(codon_counts: pd.DataFrame | dict[str, int]) -> float:
    """Calculate the effective number of codons (ENC) for the given dataframe or dictionary.

    Args:
        codon_counts: DataFrame containing codon counts or dictionary with codon counts.

    Returns:
        The calculated ENC score.
    """
    if isinstance(codon_counts, pd.DataFrame):
        counts = codon_counts.set_index("codon")["count"].to_dict()
    elif isinstance(codon_counts, dict):
        counts = codon_counts
    else:
        raise TypeError("Invalid input type. Expected pd.DataFrame or dict.")

    enc_calculator = EffectiveNumberOfCodonsModified()
    enc_score = enc_calculator.get_score(counts)
    return enc_score


def get_current_hpc_pipeline_run_name(data_type: str, chain: str, species: str):
    pipeline_name = f"run_{data_type}_{chain}_{species}"

    job_id = os.getenv("SLURM_JOB_ID") or os.getenv("PBS_JOBID")

    if job_id:
        pipeline_name += f"_job_id_{job_id}"

    return pipeline_name
