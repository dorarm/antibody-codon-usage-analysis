"""Preprocess the Observed Antibody Space (OAS) data."""

import json
import logging
import re
import string
from collections.abc import Generator
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from Bio.Seq import Seq

from src import config, dna_tables

pd.options.mode.chained_assignment = "raise"

logger = logging.getLogger(__name__)

if config.DEBUG:
    logger.setLevel(logging.DEBUG)
else:
    logger.setLevel(logging.INFO)


def format_downloads_file(downloads_file: str) -> pd.DataFrame:
    """Format the Observed Antibody Space (OAS) downloads file into a DataFrame with file details."""
    files = pd.read_table(downloads_file, header=None, names=["url"])

    # Extract and format columns from the URL
    files["url"] = files["url"].str.split(" ", expand=True)[1]
    url_splitted = files["url"].str.split("/", expand=True)
    files["dataset_name"] = url_splitted[6].astype("category")
    files["file_name"] = url_splitted[8].str.replace(".csv.gz", "")
    return files


def get_meta_dataset_file_name(
    dataset_name: str, data_type: str, chain: str | None = None
) -> str:
    if data_type == "paired":
        meta_dataset_file_name = f"{dataset_name}_{chain}_metadata.parquet"
    else:
        meta_dataset_file_name = f"{dataset_name}_metadata.parquet"

    return meta_dataset_file_name


def get_meta_data_unit(url: str) -> dict:
    """Return the metadata of a data unit."""
    meta_data_unit = ",".join(pd.read_csv(url, nrows=0).columns)
    meta_data_unit = json.loads(meta_data_unit)
    return meta_data_unit


def get_df_data_unit(
    file_path: str,
    data_type: str,
    chain: str | None = None,
    chunk_size: int | None = None,
) -> Generator[pd.DataFrame, None, None]:
    """Yield DataFrame chunks containing sequences from an OAS data unit.

    If chunk_size is None, yield the entire data unit as a single DataFrame.
    """
    columns_dtype = {
        "sequence": "string[pyarrow]",
        "sequence_alignment": "string[pyarrow]",
        "sequence_alignment_aa": "string[pyarrow]",
        "v_sequence_start": "UInt16",
        "j_sequence_end": "UInt16",
        "ANARCI_numbering": "string[pyarrow]",
        "stop_codon": "boolean",
        "vj_in_frame": "boolean",
        "v_frameshift": "boolean",
        "productive": "boolean",
        "complete_vdj": "boolean",
        "v_call": "category",
        "d_call": "category",
        "j_call": "category",
        "v_score": "float64",
        "d_score": "float64",
        "j_score": "float64",
        "v_support": "float64",
        "d_support": "float64",
        "j_support": "float64",
        "v_identity": "float64",
        "d_identity": "float64",
        "j_identity": "float64",
        "germline_alignment": "string[pyarrow]",
        "germline_alignment_aa": "string[pyarrow]",
        "c_region": "string[pyarrow]",
        "Redundancy": "uint64",
        "ANARCI_status": "string[pyarrow]",
    }

    if data_type == "paired":
        # Remove column names: ["c_region", "Redundancy"]
        columns_dtype.pop("c_region")
        columns_dtype.pop("Redundancy")

        # Add chain string to the end of the column names (only for key != ["c_region", "Redundancy"])
        columns_dtype = {
            key + "_" + chain: value for key, value in columns_dtype.items()
        }

        # Add column names: ["locus_heavy", "locus_light"] just to filter rows with mismatched chains (to handle bugs in the data)
        # Note: these columns will be removed later in the filter_df function
        columns_dtype["locus_heavy"] = "category"
        columns_dtype["locus_light"] = "category"

    observed_columns = pd.read_csv(file_path, header=1, nrows=0).columns

    # Handle missing v_frameshift and complete_vdj columns
    to_add_v_frameshift_column = False
    v_frameshift_column_name = "v_frameshift"
    complete_vdj_column_name = "complete_vdj"
    if data_type == "paired":
        v_frameshift_column_name += "_" + chain
        complete_vdj_column_name += "_" + chain

    if v_frameshift_column_name not in observed_columns:
        to_add_v_frameshift_column = True
        columns_dtype.pop(v_frameshift_column_name)

    to_add_complete_vdj_column = False
    if complete_vdj_column_name not in observed_columns:
        to_add_complete_vdj_column = True
        columns_dtype.pop(complete_vdj_column_name)

    if chunk_size is not None:
        for df_data_unit_chunk in pd.read_csv(
            file_path,
            header=1,
            usecols=columns_dtype.keys(),
            dtype=columns_dtype,
            true_values=["T"],
            false_values=["F"],
            chunksize=chunk_size,
        ):
            if data_type == "paired":
                # Change column names to be consistent with unpaired data (remove the added chain string)
                df_data_unit_chunk = df_data_unit_chunk.rename(
                    columns=lambda x: (
                        x.replace("_" + chain, "")
                        if x not in ["locus_heavy", "locus_light"]
                        else x
                    ),
                )

            if to_add_v_frameshift_column:
                # Insert it to be after "vj_in_frame" column
                vj_in_frame_position_index = df_data_unit_chunk.columns.get_loc(
                    "vj_in_frame"
                )
                df_data_unit_chunk.insert(
                    vj_in_frame_position_index + 1,
                    "v_frameshift",
                    pd.NA,
                )

            if to_add_complete_vdj_column:
                # Insert it to be after "productive" column
                productive_position_index = df_data_unit_chunk.columns.get_loc(
                    "productive"
                )
                df_data_unit_chunk.insert(
                    productive_position_index + 1,
                    "complete_vdj",
                    pd.NA,
                )

            yield df_data_unit_chunk
    else:
        df_data_unit = pd.read_csv(
            file_path,
            header=1,
            usecols=columns_dtype.keys(),
            dtype=columns_dtype,
            true_values=["T"],
            false_values=["F"],
        )
        if data_type == "paired":
            # Change column names to be consistent with unpaired data (remove the added chain string)
            df_data_unit = df_data_unit.rename(
                columns=lambda x: (
                    x.replace("_" + chain, "")
                    if x not in ["locus_heavy", "locus_light"]
                    else x
                ),
            )

        if to_add_v_frameshift_column:
            df_data_unit["v_frameshift"] = pd.NA
        if to_add_complete_vdj_column:
            df_data_unit["complete_vdj"] = pd.NA

        yield df_data_unit


def filter_mismatched_chains(df_data_unit: pd.DataFrame) -> pd.DataFrame:
    # Remove rows with mismatched chains caused by errors in the paired data
    df_data_unit_problematic = df_data_unit[
        (df_data_unit.locus_light == "H") | (df_data_unit.locus_heavy != "H")
    ]
    if not df_data_unit_problematic.empty:
        df_data_unit = df_data_unit.drop(df_data_unit_problematic.index)

    # Now no need to keep the locus columns
    df_data_unit = df_data_unit.drop(["locus_heavy", "locus_light"], axis=1)
    return df_data_unit


def filter_df(
    df_data_unit: pd.DataFrame, data_type: str
) -> tuple[pd.DataFrame | None, int]:
    """Filter sequences in the data unit DataFrame based on specific criteria."""
    num_filtered_sequences = 0
    initial_len = len(df_data_unit)

    if data_type == "paired":
        # Remove rows with mismatched chains, which occur in several paired data units
        df_data_unit = filter_mismatched_chains(df_data_unit)
        # If the filtering filtered all sequences, return None
        if df_data_unit.empty:
            return None, initial_len

    # Calculate the number of sequences filtered out
    num_filtered_sequences = initial_len - len(df_data_unit)

    # Reset the index to maintain continuity
    df_data_unit = df_data_unit.reset_index(drop=True)

    return df_data_unit, num_filtered_sequences


def preprocess_df(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess the sequences in the data unit DataFrame to get them in frame."""
    sequences_in_frame, sequences_in_frame_aa = process_sequences_in_frame(
        sequences=df.sequence_alignment,
        sequences_aa=df.sequence_alignment_aa,
    )

    (
        germlines_in_frame,
        germlines_in_frame_aa,
    ) = process_sequences_in_frame(
        sequences=df.germline_alignment,
        sequences_aa=df.germline_alignment_aa,
    )

    df_sequences_in_frame = pd.DataFrame(
        {
            "sequence_in_frame": sequences_in_frame,
            "sequence_in_frame_aa": sequences_in_frame_aa,
            "germline_in_frame": germlines_in_frame,
            "germline_in_frame_aa": germlines_in_frame_aa,
            "ANARCI_numbering": df["ANARCI_numbering"],
        },
        dtype="string[pyarrow]",
    )

    observed_columns = df.columns
    if "productive" in observed_columns:
        df_sequences_in_frame["productive"] = df["productive"].copy()
    if "complete_vdj" in observed_columns:
        df_sequences_in_frame["complete_vdj"] = df["complete_vdj"].copy()

    return df_sequences_in_frame


def verify_parquet(df, file_path, batch_size=120_000):
    """Verify that a saved Parquet file matches its source DataFrame."""
    parquet_file = pq.ParquetFile(file_path)

    try:
        if parquet_file.metadata.num_rows != len(df):
            raise ValueError(f"Parquet row count mismatch: {file_path}")

        offset = 0

        for batch in parquet_file.iter_batches(
            batch_size=batch_size, use_threads=False
        ):
            restored = batch.to_pandas(types_mapper=pd.ArrowDtype)
            expected = df.iloc[offset : offset + len(restored)]

            restored = restored.reset_index(drop=True)
            expected = expected.reset_index(drop=True)

            try:
                pd.testing.assert_index_equal(
                    expected.columns, restored.columns
                )

                for col in expected.columns:
                    left = expected[col]
                    right = restored[col]

                    # Verify that missing values occur at identical positions
                    pd.testing.assert_series_equal(
                        left.isna(), right.isna(), check_dtype=False
                    )

                    # Compare non-missing values exactly
                    mask = left.notna()

                    pd.testing.assert_series_equal(
                        left[mask].astype(object),
                        right[mask].astype(object),
                        check_exact=True,
                    )

            except AssertionError as e:
                raise ValueError(
                    f"Parquet content mismatch: {file_path}, "
                    f"row offset {offset}\n{e}"
                ) from e

            offset += len(restored)

        if offset != len(df):
            raise ValueError(f"Parquet row count mismatch: {file_path}")

    finally:
        parquet_file.close()


def parse_data_unit(
    file_path: str,
    file_name: str,
    dataset_name: str,
    output_path: str,
    data_type: str,
    chain: str | None = None,
) -> dict:
    """Parse a data unit (file) from the specific OAS dataset, save it to disk for future processing, update its metadata information and return it."""
    # Note: chain input is relevant only for paired data
    if data_type == "paired":
        file_name = f"{file_name}_{chain}"

    dataset_dir = Path(output_path) / dataset_name
    if not dataset_dir.is_dir():
        dataset_dir.mkdir(parents=True, exist_ok=True)

    df_raw_data_unit_file_name = dataset_dir / f"{file_name}_raw.parquet"

    is_data_unit_parsed = df_raw_data_unit_file_name.is_file()
    if is_data_unit_parsed:
        logger.warning(
            f"File {file_name} already parsed, but it will be parsed again now."
        )

    df_processed_data_unit_sequences_in_frame_file_name = (
        dataset_dir / f"{file_name}_processed.parquet"
    )

    chunk_size = 120_000  # Use chunks of 120k sequences to avoid memory issues
    df_raw_data_unit = []
    df_processed_data_unit_sequences_in_frame = []

    # List of columns for which we want to calculate counts to see data unit statistics
    columns_to_count = [
        "stop_codon",
        "vj_in_frame",
        "v_frameshift",
        "productive",
        "complete_vdj",
    ]

    # Initialize dictionaries to store counts for each column
    true_counts = {}
    false_counts = {}
    nan_counts = {}
    for column in columns_to_count:
        true_counts[column] = 0
        false_counts[column] = 0
        nan_counts[column] = 0

    sum_v_region_length = 0
    average_v_region_length = 0
    count_v_region_non_null_non_empty = 0
    if data_type == "unpaired":
        total_sequences_without_redundancy = 0
        total_sequences_with_redundancy = 0
        total_sequences_with_null_redundancy = 0
        total_redundancy = 0

        sum_c_region_length = 0
        average_c_region_length = 0
        count_c_region_non_null_non_empty = 0

    num_sequences = 0
    num_filtered_sequences = 0
    for df_raw_data_unit_chunk in get_df_data_unit(
        file_path, data_type, chain, chunk_size
    ):
        len_df_raw_data_unit_chunk = len(df_raw_data_unit_chunk)
        num_sequences += len_df_raw_data_unit_chunk
        # Calculate counts for each specified column
        for column in columns_to_count:
            true_counts_column_chunk = df_raw_data_unit_chunk[column].eq(True).sum()
            false_counts_column_chunk = df_raw_data_unit_chunk[column].eq(False).sum()
            nan_counts_column_chunk = df_raw_data_unit_chunk[column].isna().sum()
            assert (
                len_df_raw_data_unit_chunk
                == true_counts_column_chunk
                + false_counts_column_chunk
                + nan_counts_column_chunk
            )
            true_counts[column] += true_counts_column_chunk
            false_counts[column] += false_counts_column_chunk
            nan_counts[column] += nan_counts_column_chunk

        sum_v_region_length_chunk = (
            df_raw_data_unit_chunk["sequence_alignment"].str.replace("-", "").str.len()
        ).sum()
        sum_v_region_length += sum_v_region_length_chunk

        count_v_region_non_null_non_empty_chunk = len(
            df_raw_data_unit_chunk[
                (df_raw_data_unit_chunk["sequence_alignment"].notna())
                & (df_raw_data_unit_chunk["sequence_alignment"] != "")
            ]
        )
        count_v_region_non_null_non_empty += count_v_region_non_null_non_empty_chunk

        if data_type == "unpaired":
            total_sequences_without_redundancy_chunk = (
                df_raw_data_unit_chunk["Redundancy"] == 1
            ).sum()
            tmp_total_sequences_with_redundancy_chunk = (
                df_raw_data_unit_chunk["Redundancy"] != 1
            ).sum()
            total_sequences_with_null_redundancy_chunk = (
                df_raw_data_unit_chunk["Redundancy"].isna().sum()
            )
            total_sequences_with_redundancy_chunk = (
                tmp_total_sequences_with_redundancy_chunk
                - total_sequences_with_null_redundancy_chunk
            )
            total_redundancy_chunk = df_raw_data_unit_chunk.loc[
                (df_raw_data_unit_chunk["Redundancy"] != 1)
                & ~df_raw_data_unit_chunk["Redundancy"].isna(),
                "Redundancy",
            ].sum()
            assert (
                len_df_raw_data_unit_chunk
                == total_sequences_without_redundancy_chunk
                + tmp_total_sequences_with_redundancy_chunk
                + total_sequences_with_null_redundancy_chunk
            )
            total_sequences_without_redundancy += (
                total_sequences_without_redundancy_chunk
            )
            total_sequences_with_redundancy += total_sequences_with_redundancy_chunk
            total_sequences_with_null_redundancy += (
                total_sequences_with_null_redundancy_chunk
            )
            total_redundancy += total_redundancy_chunk

            sum_c_region_length_chunk = (
                df_raw_data_unit_chunk["c_region"].str.len()
            ).sum()
            sum_c_region_length += sum_c_region_length_chunk

            count_c_region_non_null_non_empty_chunk = len(
                df_raw_data_unit_chunk[
                    (df_raw_data_unit_chunk["c_region"].notna())
                    & (df_raw_data_unit_chunk["c_region"] != "")
                ]
            )
            count_c_region_non_null_non_empty += count_c_region_non_null_non_empty_chunk

        df_raw_data_unit_chunk, num_filtered_sequences_chunk = filter_df(
            df_raw_data_unit_chunk, data_type
        )
        num_filtered_sequences += num_filtered_sequences_chunk

        # If the filtering filtered all sequences, continue to the next chunk
        if df_raw_data_unit_chunk is None:
            continue

        df_raw_data_unit.append(df_raw_data_unit_chunk)

        df_processed_data_unit_sequences_in_frame_chunk = preprocess_df(
            df_raw_data_unit_chunk
        )
        df_processed_data_unit_sequences_in_frame.append(
            df_processed_data_unit_sequences_in_frame_chunk
        )

    # Get the metadata of the data unit and update it with information of:
    # file name, total number of sequences (raw; unfiltered), total number of sequences after filtering and all statistic counts
    num_sequences_after_filtering = num_sequences - num_filtered_sequences
    if count_v_region_non_null_non_empty == 0:
        average_v_region_length = 0
    else:
        average_v_region_length = (
            sum_v_region_length / count_v_region_non_null_non_empty
        )
    meta_data_unit = get_meta_data_unit(file_path)
    meta_data_unit = {
        "File name": file_name,
        **meta_data_unit,
        "Total preprocessed sequences": num_sequences,
        "Total preprocessed sequences after filtering": num_sequences_after_filtering,
        "Average v_region length": average_v_region_length,
        "Total True stop_codon": true_counts["stop_codon"],
        "Total False stop_codon": false_counts["stop_codon"],
        "Total Null stop_codon": nan_counts["stop_codon"],
        "Total True vj_in_frame": true_counts["vj_in_frame"],
        "Total False vj_in_frame": false_counts["vj_in_frame"],
        "Total Null vj_in_frame": nan_counts["vj_in_frame"],
        "Total True v_frameshift": true_counts["v_frameshift"],
        "Total False v_frameshift": false_counts["v_frameshift"],
        "Total Null v_frameshift": nan_counts["v_frameshift"],
        "Total True productive": true_counts["productive"],
        "Total False productive": false_counts["productive"],
        "Total Null productive": nan_counts["productive"],
        "Total True complete_vdj": true_counts["complete_vdj"],
        "Total False complete_vdj": false_counts["complete_vdj"],
        "Total Null complete_vdj": nan_counts["complete_vdj"],
    }

    if data_type == "paired":
        meta_data_unit["Chain"] = chain.title()

    if data_type == "unpaired":
        # Add c_region and Redundancy statistics to the metadata
        if count_c_region_non_null_non_empty == 0:
            average_c_region_length = 0
        else:
            average_c_region_length = (
                sum_c_region_length / count_c_region_non_null_non_empty
            )
        meta_data_unit = {
            **meta_data_unit,
            "Average c_region length": average_c_region_length,
            "Total sequences without Redundancy": total_sequences_without_redundancy,
            "Total sequences with Redundancy": total_sequences_with_redundancy,
            "Total sequences with Null Redundancy": total_sequences_with_null_redundancy,
            "Total Redundancy": total_redundancy,
        }

    if not df_processed_data_unit_sequences_in_frame:
        return meta_data_unit

    # Combine results from all chunks
    df_raw_data_unit = pd.concat(df_raw_data_unit, ignore_index=True)
    df_processed_data_unit_sequences_in_frame = pd.concat(
        df_processed_data_unit_sequences_in_frame, ignore_index=True
    )

    if data_type == "paired":
        # For the data preprocessing - add column of pair id (heavy and light chain of the same antibody have the same pair id)
        assert (
            df_processed_data_unit_sequences_in_frame.index
            == range(len(df_processed_data_unit_sequences_in_frame))
        ).all()
        df_processed_data_unit_sequences_in_frame["pair_id"] = (
            df_processed_data_unit_sequences_in_frame.index.astype("uint64")
        )

    # Save the results as parquet files
    compression = "brotli"

    df_raw_data_unit.to_parquet(
        df_raw_data_unit_file_name,
        engine="pyarrow",
        compression=compression,
    )
    verify_parquet(df_raw_data_unit, df_raw_data_unit_file_name)

    df_processed_data_unit_sequences_in_frame.to_parquet(
        df_processed_data_unit_sequences_in_frame_file_name,
        engine="pyarrow",
        compression=compression,
    )
    verify_parquet(
        df_processed_data_unit_sequences_in_frame,
        df_processed_data_unit_sequences_in_frame_file_name,
    )

    return meta_data_unit


def process_meta_dataset(meta_data_units: list[dict], data_type: str) -> pd.DataFrame:
    """Process the metadata of the entire dataset."""
    df_meta_data_units = pd.DataFrame.from_records(meta_data_units)

    df_meta_data_units_dtypes = {
        "File name": "string",
        "Run": "string",
        "Link": "category",
        "Author": "category",
        "BSource": "category",
        "BType": "category",
        "Vaccine": "category",
        "Disease": "category",
        "Age": "str",  # Note: not a numeric dtype since sometimes the age is a range
        "Subject": "category",
        "Longitudinal": "category",
        "Chain": "category",
        "Total sequences": "uint64",
        "Unique sequences": "uint64",
        "Isotype": "category",
        "Total preprocessed sequences": "uint64",
        "Total preprocessed sequences after filtering": "uint64",
        "Average v_region length": "float64",
        "Total True stop_codon": "uint64",
        "Total False stop_codon": "uint64",
        "Total Null stop_codon": "uint64",
        "Total True vj_in_frame": "uint64",
        "Total False vj_in_frame": "uint64",
        "Total Null vj_in_frame": "uint64",
        "Total True v_frameshift": "uint64",
        "Total False v_frameshift": "uint64",
        "Total Null v_frameshift": "uint64",
        "Total True productive": "uint64",
        "Total False productive": "uint64",
        "Total Null productive": "uint64",
        "Total True complete_vdj": "uint64",
        "Total False complete_vdj": "uint64",
        "Total Null complete_vdj": "uint64",
    }

    if data_type == "unpaired":
        # Add c_region and Redundancy statistics to the metadata
        df_meta_data_units_dtypes = {
            **df_meta_data_units_dtypes,
            "Average c_region length": "float64",
            "Total sequences without Redundancy": "uint64",
            "Total sequences with Redundancy": "uint64",
            "Total sequences with Null Redundancy": "uint64",
            "Total Redundancy": "uint64",
        }

    if data_type == "paired":
        # Remove column name: "Total sequences"
        df_meta_data_units_dtypes.pop("Total sequences")

    df_meta_data_units = df_meta_data_units.astype(df_meta_data_units_dtypes)
    df_meta_data_units_columns = df_meta_data_units.columns
    if "Organism" in df_meta_data_units_columns:
        # Note: sometimes both "Organism" and "Species" are present in the metadata
        df_meta_data_units["Organism"] = df_meta_data_units["Organism"].astype(
            "category"
        )
    if "Species" in df_meta_data_units_columns:
        df_meta_data_units["Species"] = df_meta_data_units["Species"].astype("category")

    # Replace slashes ('/') with '_slash_'
    for col in [
        "BSource",
        "BType",
        "Vaccine",
        "Disease",
        "Age",
        "Subject",
        "Longitudinal",
    ]:
        df_meta_data_units[col] = df_meta_data_units[col].str.replace(
            "/", "_slash_", regex=False
        )

    return df_meta_data_units


# Helper functions for parsing/preprocessing data units and datasets


class TranslationError(Exception):
    pass


def process_single_sequence_in_frame(
    sequence: str,
    sequence_aa: str,
    start_frame: int = 0,
    remove_gaps: bool = True,
) -> tuple[str, str]:
    """Process a sequence to make it in-frame.

    Find the reading frame matching the amino-acid sequence and preserve alignment gaps
    in the returned nucleotide sequence if remove_gaps is False.
    """
    original_sequence = sequence  # Save original sequence (with gaps)
    map_gapless_index_to_original = [
        i for i, char in enumerate(original_sequence) if char != "-"
    ]  # Map gapless indices to original indices
    sequence = sequence.replace("-", "")  # Remove gaps for translation (anyway)

    sequence_len = len(sequence)
    nt_sequence = Seq(sequence)

    # Check all 3 reading frames (if necessary)
    for frame in range(start_frame, 3):
        start_idx = frame
        end_idx = frame + 3 * ((sequence_len - frame) // 3) - 1
        framed_sequence = nt_sequence[start_idx : end_idx + 1]

        translated_sequence = framed_sequence.translate()
        translated_sequence = str(translated_sequence)
        if translated_sequence == sequence_aa:
            assert len(sequence_aa) == len(framed_sequence) / 3
            assert len(framed_sequence) % 3 == 0
            if remove_gaps:
                result_sequence = str(framed_sequence)
            else:
                original_start = map_gapless_index_to_original[start_idx]
                original_end = map_gapless_index_to_original[end_idx]
                result_sequence = original_sequence[original_start : original_end + 1]
                # Assert that, when gaps are removed, the gapped result matches the gapless framed sequence
                assert result_sequence.replace("-", "") == str(framed_sequence), (
                    "Mismatch: the gapless version of result_sequence does not equal str(framed_sequence)"
                )
            return (
                result_sequence,
                translated_sequence,
            )  # Translation matches, return the sequence in the correct frame
        elif translated_sequence == sequence_aa[:-1]:
            # Sometimes only the last amino acid isn't found.
            # This may be caused by the translation of partial codons that can be unambiguously determined, so we allow this case.
            assert len(sequence_aa[:-1]) == len(framed_sequence) / 3
            assert len(framed_sequence) % 3 == 0
            if remove_gaps:
                result_sequence = str(framed_sequence)
            else:
                original_start = map_gapless_index_to_original[start_idx]
                original_end = map_gapless_index_to_original[end_idx]
                result_sequence = original_sequence[original_start : original_end + 1]
                # Assert that, when gaps are removed, the gapped result matches the gapless framed sequence
                assert result_sequence.replace("-", "") == str(framed_sequence), (
                    "Mismatch: the gapless version of result_sequence does not equal str(framed_sequence)"
                )
            return result_sequence, translated_sequence
        else:
            continue  # Check the next reading frame

    raise TranslationError  # No in-frame translation matches


def process_sequences_in_frame(
    sequences: pd.Series,
    sequences_aa: pd.Series,
    remove_gaps: bool = True,
) -> tuple[list[str], list[str]]:
    """Process the sequences to make them in-frame."""
    sequences = (
        sequences.str.upper()
    )  # To make sure that all sequences are in the same form

    # For every sequence save it in-frame
    processed_sequence_in_frame_result = [
        process_single_sequence_in_frame(seq, seq_aa, remove_gaps=remove_gaps)
        for seq, seq_aa in zip(
            sequences,
            sequences_aa,
        )
    ]
    processed_sequence_in_frame, processed_sequence_in_frame_aa = [
        list(i) for i in zip(*processed_sequence_in_frame_result)
    ]

    return processed_sequence_in_frame, processed_sequence_in_frame_aa


def _get_imgt_numbering(
    start_position: int, end_position: int, is_reversed: bool = False
) -> list[str] | np.ndarray:
    """Return the IMGT numbering for the given range of positions."""
    if is_reversed:
        NUM_LETTERS = 26
        columns_letters = list(string.ascii_uppercase[:NUM_LETTERS])
        columns_letters2 = [letter + letter for letter in columns_letters]
        columns_letters = np.append("", columns_letters)
        columns_letters = np.append(columns_letters, columns_letters2)
        len_columns_letters = len(columns_letters)

        imgt_columns_odd = [
            f"{i}{c}"
            for i in range(start_position, end_position + 1, 2)
            for c in columns_letters
        ]
        imgt_columns_even = [
            f"{i}{c}"
            for i in range(start_position + 1, end_position + 1, 2)
            for c in reversed(columns_letters)
        ]

        # Shape each array such that each row will have len_columns_letters # of elements
        imgt_columns_odd = np.array(imgt_columns_odd).reshape(-1, len_columns_letters)
        imgt_columns_even = np.array(imgt_columns_even).reshape(-1, len_columns_letters)

        # Append each row of imgt_columns_odd and imgt_columns_even
        imgt_columns = np.append(imgt_columns_odd, imgt_columns_even, axis=1)

        # Shape imgt_columns to be in one row
        imgt_columns = imgt_columns.reshape(-1)
    else:
        NUM_LETTERS = 20
        columns_letters = list(string.ascii_uppercase[:NUM_LETTERS])
        columns_letters = np.append("", columns_letters)

        imgt_columns = [
            f"{i}{c}"
            for i in range(start_position, end_position + 1)
            for c in columns_letters
        ]
    return imgt_columns


def get_imgt_numbering(output: str = "columns") -> np.ndarray | dict:
    """Return the IMGT numbering assuming many optional insertions."""
    # The reversed order is being used in positions as described here: https://www.imgt.org/PDF/CSHP/IMGT_Booklet.pdf:
    # "[...] indicate the positions at the top of the BC, C′C′′, and FG loops considering loop lengths of
    # [12.10.13] (these positions are 32, 33 for BC, 60, 61 for C′C′′, and 111, 112 for FG). [...]"

    # From https://github.com/oxpig/ANARCI/tree/b22f2ee05f4fc241f558b8ccb0c522d4e7563b30:
    # IMGT     - has 128 possible positions for *all* antigen receptor types. These are supposed to be structurally equivalent.
    #            In theory these are supposed to account for all possible positions. However, insertions are possible especially
    #            at CDR3. ANARCI gives the insertion codes as letters. Insertions at CDR3 are placed symmetrically about imgt
    #            positions 111 and 112. e.g. 111-ABCD DCBA-112.

    # From https://www.imgt.org/IMGTScientificChart/Numbering/IMGTIGVLsuperfamily.html#:~:text=The%20IMGT%20unique%20numbering%20provides,%2DIMGT%3A%20105%20to%20117:
    # The IMGT unique numbering provides a standardized delimitation of the framework regions (FR1-IMGT: positions 1 to 26,
    # FR2-IMGT: 39 to 55, FR3-IMGT: 66 to 104 and FR4-IMGT: 118 to 128) and of the complementarity determining regions: CDR1-IMGT: 27 to 38,
    # CDR2-IMGT: 56 to 65 and CDR3-IMGT: 105 to 117

    # Positions:
    # fwh1:     1   to 26
    # cdrh1:    27  to 38
    # fwh2:     39  to 55
    # cdrh2:    56  to 65
    # fwh3:     66  to 104
    # cdrh3:    105 to 117
    # fwh4:     118 to 128

    imgt_fwh1 = _get_imgt_numbering(1, 26)
    imgt_cdrh1 = np.concatenate(
        (
            _get_imgt_numbering(27, 31),
            _get_imgt_numbering(32, 33, is_reversed=True),
            _get_imgt_numbering(34, 38),
        )
    )
    imgt_fwh2 = _get_imgt_numbering(39, 55)
    imgt_cdrh2 = np.concatenate(
        (
            _get_imgt_numbering(56, 59),
            _get_imgt_numbering(60, 61, is_reversed=True),
            _get_imgt_numbering(62, 65),
        )
    )
    imgt_fwh3 = _get_imgt_numbering(66, 104)
    imgt_cdrh3 = np.concatenate(
        (
            _get_imgt_numbering(105, 110),
            _get_imgt_numbering(111, 112, is_reversed=True),
            _get_imgt_numbering(113, 117),
        )
    )
    imgt_fwh4 = _get_imgt_numbering(118, 128)

    if output == "columns":
        # Combine the lists into one list
        imgt_numbering_columns = np.concatenate(
            (
                imgt_fwh1,
                imgt_cdrh1,
                imgt_fwh2,
                imgt_cdrh2,
                imgt_fwh3,
                imgt_cdrh3,
                imgt_fwh4,
            ),
            axis=0,
        )
        return imgt_numbering_columns
    elif output == "dict":
        # Convert the columns to be in dictionary inside keys of region grouping, such that
        # in each region the columns are the keys and None is the default value
        imgt_numbering_dict = {
            "fwh1": dict(zip(imgt_fwh1, [None] * len(imgt_fwh1))),
            "cdrh1": dict(zip(imgt_cdrh1, [None] * len(imgt_cdrh1))),
            "fwh2": dict(zip(imgt_fwh2, [None] * len(imgt_fwh2))),
            "cdrh2": dict(zip(imgt_cdrh2, [None] * len(imgt_cdrh2))),
            "fwh3": dict(zip(imgt_fwh3, [None] * len(imgt_fwh3))),
            "cdrh3": dict(zip(imgt_cdrh3, [None] * len(imgt_cdrh3))),
            "fwh4": dict(zip(imgt_fwh4, [None] * len(imgt_fwh4))),
        }
        return imgt_numbering_dict
    else:
        raise ValueError


def get_single_sequence_as_in_numbering(
    sequence: str, sequence_aa: str, numbered_sequence_aa: str
) -> tuple[str, str, bool]:
    """Get the sequence as in the numbering schema (keep only the subsequence that found in both)."""
    to_remove_last_numbered_aa = False
    start_position = sequence_aa.find(numbered_sequence_aa)
    if start_position == -1:
        to_remove_last_numbered_aa = True
        numbered_sequence_aa = numbered_sequence_aa[:-1]
        start_position = sequence_aa.find(numbered_sequence_aa)
    assert start_position != -1
    end_position = start_position + len(numbered_sequence_aa) - 1
    sequence = sequence[3 * start_position : 3 * (end_position + 1)]
    assert len(sequence) == 3 * len(numbered_sequence_aa)
    return sequence, numbered_sequence_aa, to_remove_last_numbered_aa


def process_sequences_numbering(
    anarci_numbering_sequences_aa: pd.Series,
    sequences: list[str],
    sequences_aa: list[str],
    dtype: str = "string",
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Process ANARCI numbering (IMGT) json strings to be in a DataFrame format."""
    # Convert ANARCI numbering (IMGT) json string to a dictionary
    anarci_numbering_sequences_aa = anarci_numbering_sequences_aa.str.replace(
        " ':", "':"
    ).str.replace("'", '"')
    # To save time, get all keys and values from the strings, without loading it first
    observed_columns = anarci_numbering_sequences_aa.apply(
        lambda x: re.findall(r'"(\d\w*)":', x)
    )
    observed_aa = anarci_numbering_sequences_aa.apply(
        lambda x: re.findall(r'":\s*"(.+?)"', x)
    )
    numbered_sequences_aa = observed_aa.apply("".join)

    unique_observed_columns = observed_columns.explode().unique()

    ordered_imgt_numbering_columns = get_imgt_numbering(output="columns")
    unique_observed_ordered_columns = [
        col for col in ordered_imgt_numbering_columns if col in unique_observed_columns
    ]

    if dtype == "int":
        for aa, int_aa in dna_tables.AA_2_INT.items():
            anarci_numbering_sequences_aa = anarci_numbering_sequences_aa.str.replace(
                '"' + aa + '"', str(int_aa)
            )

    # Unify names of fw and cdr (for light chains) to avoid problems with merging
    anarci_numbering_sequences_aa = anarci_numbering_sequences_aa.str.replace(
        '"fwl', '"fw'
    )
    anarci_numbering_sequences_aa = anarci_numbering_sequences_aa.str.replace(
        '"fwk', '"fw'
    )
    anarci_numbering_sequences_aa = anarci_numbering_sequences_aa.str.replace(
        '"cdrl', '"cdr'
    )
    anarci_numbering_sequences_aa = anarci_numbering_sequences_aa.str.replace(
        '"cdrk', '"cdr'
    )

    # And for heavy chains
    anarci_numbering_sequences_aa = anarci_numbering_sequences_aa.str.replace(
        '"fwh', '"fw'
    )
    anarci_numbering_sequences_aa = anarci_numbering_sequences_aa.str.replace(
        '"cdrh', '"cdr'
    )

    # Make sure the sequences contained in ANARCI numbering (since sometimes ANARCI numbering contains only subsequences)
    numbered_sequences_result = [
        get_single_sequence_as_in_numbering(seq, seq_aa, numbered_seq_aa)
        for seq, seq_aa, numbered_seq_aa in zip(
            sequences, sequences_aa, numbered_sequences_aa
        )
    ]
    numbered_sequences, numbered_sequences_aa, to_remove_last_numbered_aa = [
        list(i) for i in zip(*numbered_sequences_result)
    ]

    df_numbered_sequences_aa = anarci_numbering_sequences_aa.apply(json.loads)

    if dtype == "int":
        df_numbered_sequences_aa = pd.json_normalize(df_numbered_sequences_aa).astype(
            "UInt8"
        )
    elif dtype == "string":
        df_numbered_sequences_aa = pd.json_normalize(df_numbered_sequences_aa).astype(
            "string"
        )
    elif dtype == "category":
        aa_cat = pd.api.types.CategoricalDtype(list(dna_tables.AA_2_INT.keys()))
        df_numbered_sequences_aa = pd.json_normalize(df_numbered_sequences_aa).astype(
            aa_cat
        )
    else:
        raise ValueError

    df_numbered_sequences_aa = df_numbered_sequences_aa.rename(
        columns=lambda col: col.split(".", 1)[1]
    )
    df_numbered_sequences_aa = df_numbered_sequences_aa.reindex(
        columns=unique_observed_ordered_columns
    )

    # Assign NaN to the last valid index of each row, only if it is needed
    df_numbered_sequences_aa_remove_last_aa = df_numbered_sequences_aa[
        list(to_remove_last_numbered_aa)
    ]
    last_valid_idx = df_numbered_sequences_aa_remove_last_aa.apply(
        pd.Series.last_valid_index, axis=1
    )
    for i, j in zip(
        list(np.where(to_remove_last_numbered_aa)[0]), list(last_valid_idx)
    ):
        df_numbered_sequences_aa.loc[i, j] = pd.NA

    # Save the sequences from the DataFrame also as strings
    if dtype == "int":
        numbered_sequences_aa_from_df = list(
            df_numbered_sequences_aa.astype("object")
            .replace(dna_tables.INT_2_AA)
            .fillna("")
            .agg("".join, axis=1)
            .to_numpy()
        )
    else:
        numbered_sequences_aa_from_df = list(
            df_numbered_sequences_aa.fillna("").agg("".join, axis=1).to_numpy()
        )

    # Finally, when the dtype is int save the DataFrame as uint8 dtype after filling the missing values with 0
    if dtype == "int":
        df_numbered_sequences_aa = df_numbered_sequences_aa.fillna(0).astype(np.uint8)

    assert list(numbered_sequences_aa) == numbered_sequences_aa_from_df
    return df_numbered_sequences_aa, numbered_sequences_aa, numbered_sequences


def df_aa2codon(
    sequences: pd.Series, df_aa: pd.DataFrame, dtype: str = "category"
) -> pd.DataFrame:
    """Convert amino acids DataFrame to codons DataFrame."""
    combined_sequences = "".join(sequences)
    codon_combined_sequences_list = dna_tables.nt_seq2codon_seq_list(combined_sequences)

    if dtype == "int":
        num_non_nulls = (df_aa != 0).sum().sum()
    else:
        num_non_nulls = df_aa.count().sum()
    assert num_non_nulls == len(codon_combined_sequences_list)

    if dtype == "int":
        # Replace non zeros with codon values
        df_codons = df_aa.stack(future_stack=True)
        df_codons.loc[df_codons != 0] = dna_tables.codon2int(
            "".join(codon_combined_sequences_list)
        )
        df_codons = df_codons.unstack()

    elif dtype == "string":
        df_codons = df_aa.stack(future_stack=True)
        df_codons.loc[df_codons.notna()] = codon_combined_sequences_list
        df_codons = df_codons.unstack()
    elif dtype == "category":
        codon_cat = pd.api.types.CategoricalDtype(list(dna_tables.CODON_2_AA.keys()))
        df_codons = df_aa.astype("object").stack(dropna=False)
        df_codons.loc[df_codons.notna()] = codon_combined_sequences_list
        df_codons = df_codons.unstack().astype(codon_cat)
    else:
        raise ValueError
    return df_codons
