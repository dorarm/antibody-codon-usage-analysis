# Optional data directory paths (None means using the defaults in config.py)
DATA_DIR = None
RAW_DATA_DIR = None
PROCESSED_DATA_DIR = None
EXTERNAL_DATA_DIR = None

# HPC scheduler settings
HPC_PLATFORM = "slurm"  # "slurm" or "pbs"
PBS_QUEUE = "YOUR_PBS_QUEUE"
SLURM_PARTITION = "YOUR_SLURM_PARTITION"
SLURM_QOS = "YOUR_SLURM_QOS"
ENABLE_EMAIL_NOTIFICATIONS = False
NOTIFICATION_EMAIL = "YOUR_EMAIL_ADDRESS"

# Dask settings
USE_LOCAL_DASK_CLUSTER = False
DASK_DASHBOARD_PORT = 8787

DASK_CLUSTER_PROFILES = {
    # 20 jobs, 1 worker/job, 4 cores/worker, 8GB/worker
    "oas_load_paired": {
        "num_scale": 20,
        "scale_units": "jobs",
        "num_cores": 4,
        "num_processes": 1,
        "memory": "8GB",
        "wall_time": "00:30:00",
    },
    # 100 jobs, 2 workers/job, 4 cores/worker, 24GB/worker
    "oas_load_unpaired": {
        "num_scale": 100,
        "scale_units": "jobs",
        "num_cores": 8,
        "num_processes": 2,
        "memory": "48GB",
        "wall_time": "04:00:00",
    },
    # 100 jobs, 2 workers/job, 2 cores/worker, 64GB/worker
    "oas_load_unpaired_large": {
        "num_scale": 100,
        "scale_units": "jobs",
        "num_cores": 4,
        "num_processes": 2,
        "memory": "128GB",
        "wall_time": "06:00:00",
    },
    # 20 jobs, 1 worker/job, 4 cores/worker, 8GB/worker
    "oas_codon_counts_paired": {
        "num_scale": 20,
        "scale_units": "jobs",
        "num_cores": 4,
        "num_processes": 1,
        "memory": "8GB",
        "wall_time": "00:30:00",
    },
    # 50 jobs, 2 workers/job, 2 cores/worker, 48GB/worker
    "oas_codon_counts_unpaired": {
        "num_scale": 50,
        "scale_units": "jobs",
        "num_cores": 4,
        "num_processes": 2,
        "memory": "96GB",
        "wall_time": "03:30:00",
    },
    # 15 jobs, 10 workers/job, 1 core/worker, 2.4GB/worker
    "dinucleotide_randomization": {
        "num_scale": 15,
        "scale_units": "jobs",
        "num_cores": 10,
        "num_processes": 10,
        "memory": "24GB",
        "wall_time": "08:00:00",
    },
    # 10 jobs, 1 worker/job, 1 core/worker, 32GB/worker
    "sample_data_small": {
        "num_scale": 10,
        "scale_units": "workers",
        "num_cores": 1,
        "num_processes": 1,
        "memory": "32GB",
        "wall_time": "05:00:00",
    },
    # 30 jobs, 1 worker/job, 1 core/worker, 64GB/worker
    "sample_data_large": {
        "num_scale": 30,
        "scale_units": "workers",
        "num_cores": 1,
        "num_processes": 1,
        "memory": "64GB",
        "wall_time": "10:00:00",
    },
}

LOCAL_DASK_N_WORKERS = 20
LOCAL_DASK_THREADS_PER_WORKER = 1
LOCAL_DASK_MEMORY_LIMIT = "16GB"
