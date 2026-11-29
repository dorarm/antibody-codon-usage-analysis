# Evidence of codon usage selection in antibodies

This repository contains the analysis code accompanying the paper "Evidence of codon usage selection in antibodies".

## Repository structure

```text
.
├── Makefile                    # Commands for running the pipelines
├── README.md                   # Repository documentation
├── data/                       # Input and processed data (not included)
├── env.yaml                    # Ploomber pipeline parameters
├── environment.full.yml        # Full Conda/Mamba environment specification
├── environment.yml             # Conda/Mamba environment specification
├── grid.py                     # Parameter grids for pipeline tasks
├── hooks.py                    # Pipeline execution hooks
├── logs/                       # Execution logs (generated)
├── notebooks/                  # Notebooks used in pipeline tasks
├── paper_figures.py            # Paper-figure assembly
├── pipeline.paper_figures.yaml # Paper-figure pipeline
├── pipeline.yaml               # Analysis pipeline
├── reports/                    # Analysis outputs and figures (generated)
├── scripts/                    # Original OAS data download scripts
├── slurm/ (or pbs/)            # HPC logs (generated)
└── src/                        # Source code and configuration
    ├── config.py               # Project configuration, paths, and analysis parameters
    ├── dask_config.py          # Dask cluster initialization
    ├── user_config.py          # Customized copy of user_config_example.py (not included)
    ├── user_config_example.py  # User configuration template
    └── ...                     # Other source modules
```

## Software environment

Software dependencies are specified in `environment.yml`.
A full environment export is provided in `environment.full.yml`.

Create and activate the environment:

```bash
mamba env create -f environment.yml
mamba activate myabs
```

## Configuration

### HPC and Dask

The workflow supports PBS and Slurm through Dask-Jobqueue, as well as local Dask execution.

Before running the workflow, create a user-specific configuration file:

```bash
cp src/user_config_example.py src/user_config.py
```

Edit `src/user_config.py` according to your computing environment:

- `HPC_PLATFORM`: high-performance computing (HPC) scheduler (`"slurm"` or `"pbs"`)
- `PBS_QUEUE`: PBS queue name
- `SLURM_PARTITION`: Slurm partition name
- `SLURM_QOS`: Slurm QoS name
- `DASK_DASHBOARD_PORT`: Dask dashboard port (default: `8787`)
- `DASK_CLUSTER_PROFILES`: Dask resource profiles used by different analysis tasks

For local execution, set `USE_LOCAL_DASK_CLUSTER = True` and adjust `LOCAL_DASK_N_WORKERS`, `LOCAL_DASK_THREADS_PER_WORKER`, and `LOCAL_DASK_MEMORY_LIMIT` according to the available resources.

Note that some analysis tasks require substantial computational resources. Therefore, the entire workflow was executed on an HPC cluster using Slurm rather than locally.

### Email notifications

Optional email notifications can be used to monitor long-running analyses, providing alerts when individual tasks fail or when pipeline executions fail or complete successfully.

To enable email notifications sent through Slurm or PBS, set `ENABLE_EMAIL_NOTIFICATIONS = True` and configure `NOTIFICATION_EMAIL` in `src/user_config.py`.

## Data

The following instructions assume the default data paths defined in `src/config.py`. Custom data directory paths can be specified in `src/user_config.py`.

```text
data/
├── external/
│   ├── ensembl/
│   │   └── biomart/  # Downloaded automatically
│   │       └── <species>/*.fasta
│   └── ncbi/
│       └── <species>/<assembly>/<assembly>_genomic.gbff
├── processed/  # Generated
│   └── oas/
│       ├── paired/
│       │   └── <dataset>/*.parquet
│       └── unpaired/
│           └── <dataset>/*.parquet
└── raw/
    └── oas/
        ├── paired/
        │   └── *.csv.gz
        └── unpaired/
            └── *.csv.gz
```

### Observed Antibody Space (OAS)

Antibody sequences are obtained from the [Observed Antibody Space (OAS)](https://opig.stats.ox.ac.uk/webapps/oas/) database ([paired](https://opig.stats.ox.ac.uk/webapps/oas/oas_paired) and [unpaired](https://opig.stats.ox.ac.uk/webapps/oas/oas_unpaired)).

The original `bulk_download.sh` scripts used in this study are provided in `scripts/oas/paired/` and `scripts/oas/unpaired/`.

To download the `.csv.gz` files, run the following commands from the project root (requires `wget`):

```bash
mkdir -p data/raw/oas/{paired,unpaired}
(cd data/raw/oas/paired && bash ../../../../scripts/oas/paired/bulk_download.sh)
(cd data/raw/oas/unpaired && bash ../../../../scripts/oas/unpaired/bulk_download.sh)
```

### NCBI reference genomes

Coding sequences (CDS) are extracted from the following NCBI reference
genome assemblies:

| Species | NCBI assembly |
| :--- | :--- |
| human | [GCF_000001405.40_GRCh38.p14](https://ftp.ncbi.nlm.nih.gov/genomes/refseq/vertebrate_mammalian/Homo_sapiens/all_assembly_versions/GCF_000001405.40_GRCh38.p14/) |
| mouse | [GCF_000001635.27_GRCm39](https://ftp.ncbi.nlm.nih.gov/genomes/refseq/vertebrate_mammalian/Mus_musculus/all_assembly_versions/GCF_000001635.27_GRCm39/) |
| rat | [GCF_015227675.2_mRatBN7.2](https://ftp.ncbi.nlm.nih.gov/genomes/refseq/vertebrate_mammalian/Rattus_norvegicus/all_assembly_versions/GCF_015227675.2_mRatBN7.2/) |
| rabbit | [GCF_009806435.1_UM_NZW_1.0](https://ftp.ncbi.nlm.nih.gov/genomes/refseq/vertebrate_mammalian/Oryctolagus_cuniculus/all_assembly_versions/GCF_009806435.1_UM_NZW_1.0/) |
| rhesus | [GCF_003339765.1_Mmul_10](https://ftp.ncbi.nlm.nih.gov/genomes/refseq/vertebrate_mammalian/Macaca_mulatta/all_assembly_versions/GCF_003339765.1_Mmul_10/) |
| camel | [GCF_000767855.1_Ca_bactrianus_MBC_1.0](https://ftp.ncbi.nlm.nih.gov/genomes/refseq/vertebrate_mammalian/Camelus_bactrianus/all_assembly_versions/GCF_000767855.1_Ca_bactrianus_MBC_1.0/) |

Download the corresponding `<assembly>_genomic.gbff.gz` files from the linked NCBI
assembly directories and decompress them into the directory structure shown above.

### Ensembl BioMart protein-family data

Protein-family coding sequences are downloaded automatically from [Ensembl BioMart (release 115)](https://sep2025.archive.ensembl.org/biomart/martservice).

The following identifiers are used:

- Gene Ontology (GO): `GO:0003823`, `GO:0030234`, `GO:0005215`
- PANTHER: `PTHR16675`, `PTHR24356`, `PTHR18945`
- InterPro: `IPR007110`, `IPR001650`, `IPR000719`

## Running the analyses and generating the paper figures

The workflow uses Ploomber [1] and Dask [2].

Before running the analyses, configure the computational environment and obtain the required data as described in the Data section.

Run the following commands from the project root.

### Run main analysis

The default parameters in `env.yaml` are used for the main paper analysis and figures:

```yaml
data_type: unpaired
chain: heavy
species: human
```

To run preprocessing, analysis, and paper-figure generation:

```bash
make main
```

Running `make` without arguments is equivalent to `make main`.

Edit `env.yaml` to run a different parameter combination.

### Running individual stages

The workflow stages can also be executed separately, in order:

```bash
make main-preprocess
make main-analysis
make main-figures
```

GNU Make is required to run the Makefile commands. Alternatively, the equivalent Ploomber commands are:

```bash
ploomber build --partially 2.1-filter-antibody-data-units
ploomber build --partially build-paper-analyses
ploomber build --entry-point pipeline.paper_figures.yaml --force
```

### Run all analyses

To run preprocessing, all analyses (including the main analysis), and paper-figure generation for all 16 data type, chain, and species combinations used in the study, execute:

```bash
make all
```

To process multiple species in parallel within each data type, use the GNU Make `-j` option (optionally combined with `-k` to continue execution where possible in case of failures, e.g., HPC-related issues):

```bash
make -j3 -k all
```

If execution is interrupted or fails, rerun the same command. Ploomber will skip successfully completed tasks and execute the remaining tasks.

The supported combinations are:

| Data type | Chain | Species |
| :--- | :--- | :--- |
| unpaired | heavy | human, mouse, rat, rhesus, camel, rabbit |
| unpaired | light | human, mouse, rat, rhesus |
| paired | heavy | human, mouse, rat |
| paired | light | human, mouse, rat |

Light-chain analyses for camel and rabbit are excluded due to the lack of corresponding antibody data.

Execution logs for each parameter combination are saved in a timestamped subdirectory under `logs/`, with filenames of the form `<data_type>-<chain>-<species>.log`. Each invocation of `make all` creates a separate log directory.

Running all combinations requires substantial computational resources. Adjust the level of parallelism according to the available HPC resources.

### Paper figures

The paper-figure pipeline generates Figures 2, 3, and 5-7, Supplementary Figures 1-21, and an intermediate composition for Figure 4 (the final Figure 4 was created by manually adapting Supplementary Figures 18-21).

Figures are saved in SVG, PNG, and PDF formats under `reports/paper_figures/figures/`.

For parameter combinations with insufficient data, some figures or individual panels may not be generated.

## Software references

The effective number of codons (ENC) implementation in `src/enc_modified.py` is adapted from the `codon-bias` Python package (version 0.3.1) [3], with modifications to support calculations directly from codon-count dictionaries.

[1] Ploomber (Python package). <https://github.com/ploomber/ploomber>.

[2] Dask Development Team. Dask: Library for dynamic task scheduling. <https://dask.org> (2016).

[3] Diament, A. codon-bias (Python package) [Computer software]. Zenodo. <https://doi.org/10.5281/zenodo.8039451> (2022).
