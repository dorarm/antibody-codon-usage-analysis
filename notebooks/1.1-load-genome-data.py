# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.15.2
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# ## Load Genomic Data

# %%
# %load_ext autoreload
# %autoreload 2

# %% tags=["parameters"]
upstream = None
product = None


# %%
from pathlib import Path

import pandas as pd
from Bio import SeqIO

from src import config

# %% [markdown]
# ### Data download details
# The genomic data consist of coding sequences (CDS) from selected
# [NCBI RefSeq genomes](https://ftp.ncbi.nlm.nih.gov/genomes/refseq/vertebrate_mammalian/).
# See the NCBI reference genomes section of `README.md` for the reference genome assemblies and download instructions.

# %%
GENOME_DIR = config.EXTERNAL_DATA_DIR / "ncbi"

if species == "human":
    ASSEMBLY = "GCF_000001405.40_GRCh38.p14"
elif species == "mouse":
    ASSEMBLY = "GCF_000001635.27_GRCm39"
elif species == "rat":
    ASSEMBLY = "GCF_015227675.2_mRatBN7.2"
elif species == "rabbit":
    ASSEMBLY = "GCF_009806435.1_UM_NZW_1.0"
elif species == "rhesus":
    ASSEMBLY = "GCF_003339765.1_Mmul_10"
elif species == "camel":
    ASSEMBLY = "GCF_000767855.1_Ca_bactrianus_MBC_1.0"
else:
    raise ValueError(f"Unsupported species: {species}")

SPECIES_GENOME_DIR = GENOME_DIR / species / ASSEMBLY
genome_file_path = SPECIES_GENOME_DIR / f"{ASSEMBLY}_genomic.gbff"


# %% [markdown]
# ### Extract the coding sequences and validate their translations

# %%
# %%time
sequences = []
sequences_aa = []
number_of_gbff_records = 0
cds_count = 0
cds_count_no_translation = 0
cds_count_same_translation = 0
cds_count_different_translation = 0
filtered_cds_count = 0

# Iterate through the input GenBank file
for record in SeqIO.parse(genome_file_path, "genbank"):
    number_of_gbff_records += 1
    for feature in record.features:
        if feature.type == "CDS":
            cds_count += 1

            if "exception" in feature.qualifiers:
                filtered_cds_count += 1
                continue
            if "transl_except" in feature.qualifiers:
                filtered_cds_count += 1
                continue
            # Check that the translation table qualifier is 1 (the standard)
            if (
                "transl_table" in feature.qualifiers
                and feature.qualifiers["transl_table"][0] != "1"
            ):
                filtered_cds_count += 1
                continue

            feature_seq = feature.extract(record.seq)
            # Convert the sequence to be in frame
            assert "codon_start" in feature.qualifiers
            feature_seq_in_frame = feature_seq[
                int(feature.qualifiers["codon_start"][0]) - 1 :
            ]
            # Cut the end of the sequence if it is not divisible by 3
            remainder = len(feature_seq_in_frame) % 3
            if remainder != 0:
                feature_seq_in_frame = feature_seq_in_frame[:-remainder]

            # Check if the translation is equal to the one saved in the translation qualifier
            if "translation" in feature.qualifiers:
                feature_seq_in_frame_aa = str(
                    feature_seq_in_frame.translate(to_stop=True)
                )
                if feature_seq_in_frame_aa == feature.qualifiers["translation"][0]:
                    cds_count_same_translation += 1
                    sequences.append(feature_seq_in_frame)
                    sequences_aa.append(feature_seq_in_frame_aa)
                elif (
                    feature_seq_in_frame_aa == feature.qualifiers["translation"][0][:-1]
                ):
                    # Note: the difference is only in the absence of the last amino acid
                    # So we consider it as the same translation
                    cds_count_same_translation += 1
                    sequences.append(feature_seq_in_frame)
                    sequences_aa.append(feature_seq_in_frame_aa)
                else:
                    feature_seq_in_frame_aa = str(
                        feature_seq_in_frame.translate(cds=True, to_stop=True)
                    )
                    if feature_seq_in_frame_aa == feature.qualifiers["translation"][0]:
                        cds_count_same_translation += 1
                        sequences.append(feature_seq_in_frame)
                        sequences_aa.append(feature_seq_in_frame_aa)
                    else:
                        cds_count_different_translation += 1
                        filtered_cds_count += 1
            else:
                cds_count_no_translation += 1
                filtered_cds_count += 1

assert cds_count_no_translation == 0
assert cds_count_different_translation == 0
print("Stats before filtering:")
print(f"Number of gbff records: {number_of_gbff_records}")
print(f"Number of CDS sequences: {cds_count}")
print(f"Number of filtered CDS sequences: {filtered_cds_count}")
print("Stats after filtering:")
print(f"Number of CDS sequences with same translation: {cds_count_same_translation}")
print(f"Number of CDS sequences with no translation: {cds_count_no_translation}")
print(
    f"Number of CDS sequences with different translation: {cds_count_different_translation}"
)

# %%
# Convert the sequences to be in a DataFrame
df_cds = pd.DataFrame(
    {"seq": sequences, "seq_aa": sequences_aa}, dtype="string[pyarrow]"
)
df_cds

# %% [markdown]
# ### Save the sequences

# %%
df_cds.to_parquet(Path(product["df"]), index=False)
