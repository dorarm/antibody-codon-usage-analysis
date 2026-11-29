import warnings

import dask
from dask.distributed import Client, LocalCluster
from dask_jobqueue import PBSCluster, SLURMCluster

from src import config


def init_cluster(
    profile: str | None = None,
    port: int = config.DASK_DASHBOARD_PORT,
    memory: str | None = None,
    num_cores: int | None = None,
    num_processes: int | None = None,
    wall_time: str | None = None,
    num_scale: int | None = None,
    scale_units: str | None = None,
    display_job_script: bool = False,
    hpc_platform: str = config.HPC_PLATFORM,
) -> tuple[Client, PBSCluster | SLURMCluster | LocalCluster]:
    """Initialize a Slurm, PBS or local Dask cluster."""

    # Increase timeouts to avoid unnecessary failures
    dask.config.set({"distributed.comm.timeouts.connect": "120s"})
    dask.config.set({"distributed.comm.timeouts.tcp": "120s"})
    dask.config.set({"distributed.scheduler.locks.lease-timeout": "120s"})

    if config.USE_LOCAL_DASK_CLUSTER:
        n_workers = config.LOCAL_DASK_N_WORKERS
        threads_per_worker = config.LOCAL_DASK_THREADS_PER_WORKER
        memory = config.LOCAL_DASK_MEMORY_LIMIT
        warnings.warn(
            f"Using local Dask cluster with {n_workers} workers, "
            f"{threads_per_worker} threads per worker, and {memory} memory per worker. "
            "To disable it, set USE_LOCAL_DASK_CLUSTER = False in src/user_config.py.",
            stacklevel=2,
        )
        cluster = LocalCluster(
            n_workers=n_workers,
            threads_per_worker=threads_per_worker,
            dashboard_address=f":{port}",
            memory_limit=memory,
        )
        client = Client(cluster)
        return client, cluster

    if profile is None:
        raise ValueError("A profile is required for PBS or Slurm clusters")

    profile_cfg = config.DASK_CLUSTER_PROFILES[profile]

    if memory is None:
        memory = profile_cfg["memory"]
    if num_cores is None:
        num_cores = profile_cfg["num_cores"]
    if num_processes is None:
        num_processes = profile_cfg["num_processes"]
    if wall_time is None:
        wall_time = profile_cfg["wall_time"]
    if num_scale is None:
        num_scale = profile_cfg["num_scale"]
    if scale_units is None:
        scale_units = profile_cfg["scale_units"]

    config.DASK_LOGS_DIR.mkdir(parents=True, exist_ok=True)

    if hpc_platform == "pbs":
        cluster = PBSCluster(
            cores=num_cores,
            memory=memory,
            processes=num_processes,
            queue=config.PBS_QUEUE,
            walltime=wall_time,
            scheduler_options={"dashboard_address": f":{port}"},
            name="worker",
            # Set the PBS job name explicitly
            job_directives_skip=["-N"],
            job_extra_directives=["-N worker", "-V"],
            log_directory=str(config.DASK_LOGS_DIR),
            job_script_prologue=[
                f"cd {config.NOTEBOOKS_DIR}",
                "export MALLOC_TRIM_THRESHOLD_=65536",
            ],
        )
    elif hpc_platform == "slurm":
        cluster = SLURMCluster(
            cores=num_cores,
            memory=memory,
            processes=num_processes,
            queue=config.SLURM_PARTITION,  # In Slurm, this is the partition name
            walltime=wall_time,
            scheduler_options={"dashboard_address": f":{port}"},
            job_name="worker",
            log_directory=str(config.DASK_LOGS_DIR),
            job_script_prologue=[
                f"cd {config.NOTEBOOKS_DIR}",
                "export MALLOC_TRIM_THRESHOLD_=65536",
            ],
            job_extra_directives=[f"--qos={config.SLURM_QOS}", "--export=ALL"],
        )
    else:
        raise ValueError(f"Unsupported HPC platform: {hpc_platform}")

    if display_job_script:
        print(cluster.job_script())

    # Scale by HPC jobs or Dask workers. One job may launch multiple workers.
    if scale_units == "jobs":
        cluster.scale(jobs=num_scale)
    elif scale_units == "workers":
        cluster.scale(num_scale)
    else:
        raise ValueError("scale_units must be either 'jobs' or 'workers'")

    client = Client(cluster)

    return client, cluster
