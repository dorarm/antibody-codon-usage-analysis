import pandas as pd

from src import config, utils


def get_species_grid() -> list[str]:
    return ["human", "mouse", "rat", "rabbit", "rhesus", "camel"]


def get_protein_family_grid() -> list[str]:
    return [
        "GO:0003823",
        "GO:0030234",
        "GO:0005215",
        "PTHR16675",
        "PTHR24356",
        "PTHR18945",
        "IPR007110",
        "IPR001650",
        "IPR000719",
    ]


def get_protein_family_species_grid() -> list[str]:
    return get_species_grid()


def get_random_seed_grid(grid_type: str) -> list[int]:
    step_size = 1000
    if grid_type in ("measure_randomization", "codon_frequency_comparison"):
        base = 0
    elif grid_type == "position_analysis":
        base = 1
    else:
        raise ValueError(f"Unsupported grid type: {grid_type}")

    number_of_steps = config.NUM_RANDOM_SEEDS_PER_ANALYSIS
    return [base + i * step_size for i in range(number_of_steps)]


def get_antibody_grid(
    grid_type: str,
    data_type: str | None = None,
    chain: str | None = None,
    species: str | None = None,
) -> list[str]:
    CRITERIA_TO_COLUMN = utils.CRITERIA_TO_COLUMN
    if grid_type == "criteria":
        return list(CRITERIA_TO_COLUMN)

    if grid_type not in CRITERIA_TO_COLUMN:
        raise ValueError(f"Unsupported grid type: {grid_type}")

    if data_type is None or chain is None or species is None:
        raise ValueError("data_type, chain, and species are required.")

    load_antibody_task = "1.0-load-antibody-data"
    filter_antibody_task = "2.1-filter-antibody-data-units"

    df_meta_datasets1_path = (
        config.REPORTS_DIR
        / data_type
        / "variables"
        / load_antibody_task
        / "df_meta_datasets.parquet"
    )
    df_meta_datasets2_path = (
        config.REPORTS_DIR
        / data_type
        / chain
        / species
        / "variables"
        / filter_antibody_task
        / "antibody_codon_counts_for_each_data_unit.parquet"
    )

    # Allow Ploomber to construct the DAG before preprocessing outputs exist
    if not (df_meta_datasets1_path.exists() and df_meta_datasets2_path.exists()):
        return ["dummy", "grid"]

    df_meta_datasets1 = pd.read_parquet(df_meta_datasets1_path)
    df_meta_datasets2 = pd.read_parquet(df_meta_datasets2_path)

    if grid_type == "species":
        return (
            df_meta_datasets1[CRITERIA_TO_COLUMN[grid_type]]
            .replace(utils.SPECIES_TO_STR)
            .unique()
            .tolist()
        )
    elif grid_type in CRITERIA_TO_COLUMN:
        return df_meta_datasets2[CRITERIA_TO_COLUMN[grid_type]].unique().tolist()
    else:
        raise ValueError(f"Unsupported grid type: {grid_type}")
