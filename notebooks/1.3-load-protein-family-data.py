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
# ## Load Protein Family Data


# %%
# %load_ext autoreload
# %autoreload 2

# %% tags=["parameters"]
upstream = None
product = None


# %%
import time
from pathlib import Path

import pandas as pd
import requests
from Bio import SeqIO
from Bio.Data import CodonTable
from Bio.Seq import Seq

from src import config

# %% [markdown]
# ### Data download details
# The protein-family coding sequences are downloaded automatically from
# [Ensembl BioMart (release 115)](https://sep2025.archive.ensembl.org/biomart/martservice)
# using its API.
# See the Ensembl BioMart protein-family data section of `README.md`
# for the identifiers used.
# The downloaded sequences are processed and validated below.

# %%
BIOMART_DIR = config.EXTERNAL_DATA_DIR / "ensembl" / "biomart"

# Define parameters
species_to_biomart_dataset = {
    "human": "hsapiens_gene_ensembl",
    "mouse": "mmusculus_gene_ensembl",
    "rat": "rnorvegicus_gene_ensembl",
    "rabbit": "ocuniculus_gene_ensembl",
    "rhesus": "mmulatta_gene_ensembl",
    "camel": "cdromedarius_gene_ensembl",
}

go_terms_descriptions = {
    # See descriptions at https://www.ebi.ac.uk/QuickGO and https://geneontology.org/
    "GO:0003823": "antigen binding",
    "GO:0030234": "enzyme regulator activity",
    "GO:0005215": "transporter activity",
}

panther_ids_descriptions = {
    # See https://www.pantherdb.org/
    "PTHR16675": "MHC CLASS I-RELATED",
    "PTHR24356": "SERINE/THREONINE-PROTEIN KINASE",
    "PTHR18945": "NEUROTRANSMITTER GATED ION CHANNEL",
}

interpro_ids_descriptions = {
    # See https://www.ebi.ac.uk/interpro/
    "IPR007110": "Immunoglobulin-like domain",
    "IPR001650": "Helicase, C-terminal",
    "IPR000719": "Protein kinase domain",
}


# %%
def identify_database(id):
    if id.startswith("GO:"):
        # Gene Ontology (GO)
        return "go"
    elif id.startswith("PTHR"):
        # PANTHER
        return "hmmpanther"
    elif id.startswith("IPR"):
        # InterPro
        return "interpro"
    else:
        raise ValueError("Unknown database")


# %%
database = identify_database(term_id)
database


# %%
def query_biomart(
    species_name: str,
    biomart_dataset: str,
    seq_type: str,
    filter_name: str,
    filter_value: str,
    save_dir: str,
    max_attempts: int = 3,
) -> Path:
    # Create a Path object for the save directory
    save_path = Path(save_dir)
    # Ensure the save directory exists
    save_path.mkdir(parents=True, exist_ok=True)

    # Construct the XML query
    query = f"""<?xml version="1.0" encoding="UTF-8"?>
                <!DOCTYPE Query>
                <Query  virtualSchemaName = "default" formatter = "FASTA" header = "0" uniqueRows = "0" count = "" datasetConfigVersion = "0.6" >
                            
                    <Dataset name = "{biomart_dataset}" interface = "default" >
                        <Filter name = "{filter_name}" value = "{filter_value}"/>
                        <Attribute name = "ensembl_gene_id" />
                        <Attribute name = "ensembl_gene_id_version" />
                        <Attribute name = "ensembl_transcript_id" />
                        <Attribute name = "ensembl_transcript_id_version" />
                        <Attribute name = "description" />
                        <Attribute name = "external_gene_name" />
                        <Attribute name = "gene_biotype" />
                        <Attribute name = "version" />
                        <Attribute name = "uniprotswissprot" />
                        <Attribute name = "ensembl_peptide_id" />
                        <Attribute name = "ensembl_peptide_id_version" />
                        <Attribute name = "{seq_type}" />
                    </Dataset>
                </Query>"""

    # Define the URL for the BioMart API - Ensembl BioMart (release 115)
    url = "https://sep2025.archive.ensembl.org/biomart/martservice"

    # Make the POST request
    for attempt in range(max_attempts):
        try:
            response = requests.post(url, data={"query": query}, timeout=(60, 1800))
            response.raise_for_status()  # Raises an HTTPError if the response was an error

            # Construct the file path
            if seq_type == "peptide":
                seq_label = "_aa"
            else:
                seq_label = ""
            file_path = (
                save_path
                / f"{species_name}_{filter_name}_{filter_value}{seq_label}.fasta"
            )

            # Save the response content (FASTA file)
            with open(file_path, "w") as file:
                file.write(response.text)
            # Exit the loop on success
            return file_path
        except requests.exceptions.HTTPError as e:
            print(f"HTTP Error on attempt {attempt + 1}: {e}")
        except requests.exceptions.RequestException as e:
            print(f"Request Error on attempt {attempt + 1}: {e}")
        time.sleep(10)  # Wait for 10 seconds before the next attempt

    raise RuntimeError("Maximum attempts reached. Request failed.")


# %%
# %%time
biomart_species_dir = BIOMART_DIR / species
max_attempts = 10
file_path = query_biomart(
    species,
    species_to_biomart_dataset[species],
    "coding",
    database,
    term_id,
    biomart_species_dir,
    max_attempts=max_attempts,
)
file_path

# %%
# %%time
file_path_aa = query_biomart(
    species,
    species_to_biomart_dataset[species],
    "peptide",
    database,
    term_id,
    biomart_species_dir,
    max_attempts=max_attempts,
)
file_path_aa

# %% [markdown]
# ### Extract the coding sequences and validate their translations

# %%
# Initialize lists to store identifiers and sequences
identifiers = []
sequences = []
sequences_aa = []

# Read the FASTA file
for seq_record in SeqIO.parse(file_path, "fasta"):
    seq = str(seq_record.seq)

    # Trim the sequence to make its length divisible by 3
    trim_length = len(seq) % 3
    if trim_length != 0:
        seq = seq[:-trim_length]

    identifiers.append(seq_record.id)
    sequences.append(seq)

# Create a DataFrame
df_sequences = pd.DataFrame(
    {
        "identifier": identifiers,
        "seq": sequences,
    },
    dtype="string[pyarrow]",
)

df_sequences = df_sequences.sort_values(by="identifier")
df_sequences["ensembl_gene_id"] = df_sequences["identifier"].str.split("|").str[0]
df_sequences = df_sequences.drop_duplicates(subset=["ensembl_gene_id"])
df_sequences

# %%
# Initialize lists to store identifiers and sequences
identifiers = []
sequences_aa = []

# Read the FASTA file
for seq_record in SeqIO.parse(file_path_aa, "fasta"):
    identifiers.append(seq_record.id)
    sequences_aa.append(str(seq_record.seq))

# Create a DataFrame
df_sequences_aa = pd.DataFrame(
    {
        "identifier": identifiers,
        "seq_aa": sequences_aa,
    },
    dtype="string[pyarrow]",
)

df_sequences_aa = df_sequences_aa.sort_values(by="identifier")
df_sequences_aa["ensembl_gene_id"] = df_sequences_aa["identifier"].str.split("|").str[0]
df_sequences_aa = df_sequences_aa.drop_duplicates(subset=["ensembl_gene_id"])

# Remove trailing asterisks from each sequence
df_sequences_aa["seq_aa"] = df_sequences_aa["seq_aa"].str.rstrip("*")
df_sequences_aa


# %%
def translate_nucleotide_to_protein(nucleotide_seq):
    seq_obj = Seq(nucleotide_seq)
    protein_seq = str(seq_obj.translate(to_stop=True))
    return protein_seq


# Translate nucleotide sequences and add them to a new column
df_sequences["translated_seq"] = df_sequences["seq"].apply(
    translate_nucleotide_to_protein
)
df_sequences

# %%
# Merge the two DataFrames on the identifier
df_merged = pd.merge(
    df_sequences, df_sequences_aa, on="identifier", suffixes=("_nuc", "_amino")
)

# Compare the sequences
# Note: if the difference is only in the absence of the last amino acid we consider it as the same translation
df_merged["is_match"] = df_merged.apply(
    lambda row: (
        row["translated_seq"] == row["seq_aa"]
        or row["translated_seq"] == row["seq_aa"][:-1]
    ),
    axis=1,
)
df_merged

# %%
assert not df_merged.empty, "No valid coding sequences were retrieved."

# Check if all translations are a match
all_match = df_merged["is_match"].all()
print("All translations match:", all_match)

# %%
# Identify rows with mismatches
mismatched_indices = df_merged[~df_merged["is_match"]].index
mismatched_indices


# %%
def translate_with_cds(seq):
    seq_obj = Seq(seq)
    try:
        # Try translating as a complete coding sequence
        return str(seq_obj.translate(cds=True, to_stop=True))
    except CodonTable.TranslationError:
        try:
            # If there's an error, try translating up to the first stop codon
            return str(seq_obj.translate(to_stop=True))
        except CodonTable.TranslationError:
            # If there's still an error, translate without stopping at the first stop codon
            return str(seq_obj.translate(to_stop=False))


# Translate only the mismatched nucleotide sequences
df_merged.loc[mismatched_indices, "translated_seq"] = df_merged.loc[
    mismatched_indices, "seq"
].apply(translate_with_cds)

# Compare the sequences
# Note: if the difference is only in the absence of the last amino acid we consider it as the same translation
df_merged["is_match"] = df_merged.apply(
    lambda row: (
        row["translated_seq"] == row["seq_aa"]
        or row["translated_seq"] == row["seq_aa"][:-1]
    ),
    axis=1,
)
df_merged

# %%
# Check if all translations are a match
all_match = df_merged["is_match"].all()
print("All translations match:", all_match)

# %%
# Identify rows with mismatches
mismatched_indices = df_merged[~df_merged["is_match"]].index
mismatched_indices

# %%
df_merged[~df_merged["is_match"]]


# %%
def has_internal_stop_codon(seq):
    seq_obj = Seq(seq)
    return "*" in str(seq_obj.translate(to_stop=False))[:-1]


# Filter out sequences with internal stop codons
df_merged = df_merged[~df_merged["seq"].apply(has_internal_stop_codon)]
df_merged

# %%
assert not df_merged.empty, "No valid coding sequences were retrieved."

# Check if all translations are a match
all_match = df_merged["is_match"].all()
assert all_match
print("All translations match:", all_match)

# %% [markdown]
# ### Save the sequences

# %%
df_merged = df_merged[["seq", "seq_aa"]]
df_merged

# %%
df_merged.to_parquet(Path(product["df"]), index=False)
