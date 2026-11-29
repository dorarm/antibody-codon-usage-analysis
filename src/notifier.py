import os
import re
import subprocess
import tempfile
from datetime import datetime

from src import config

HPC_PLATFORM = config.HPC_PLATFORM
if HPC_PLATFORM == "pbs":
    HPC_DEFAULT_QUEUE = config.PBS_QUEUE
elif HPC_PLATFORM == "slurm":
    HPC_DEFAULT_QUEUE = config.SLURM_PARTITION
else:
    raise ValueError(f"Unsupported HPC platform: {HPC_PLATFORM}")


def send_notification(
    job_name="STDIN",
    email=config.NOTIFICATION_EMAIL,
    hpc_platform=HPC_PLATFORM,
    queue=HPC_DEFAULT_QUEUE,
    output_directory=config.NOTIFIER_LOGS_DIR,
):
    """Send an email notification via a dummy HPC job, using its name as the message."""
    if not config.ENABLE_EMAIL_NOTIFICATIONS:
        return

    if not email or email == "YOUR_EMAIL_ADDRESS":
        raise ValueError(
            "Configure NOTIFICATION_EMAIL in src/user_config.py "
            "before enabling email notifications."
        )

    # Convert the job_name string into a format suitable for an HPC job name
    job_name = convert_to_hpc_job_name(job_name)

    # Dummy command for the HPC job
    dummy_command = f"echo 'Notification: Job {job_name} executed.'"

    os.makedirs(output_directory, exist_ok=True)

    # Construct the job submission command as a list of arguments
    if hpc_platform == "pbs":
        qsub_command = [
            "qsub",
            "-q",
            queue,
            "-N",
            job_name,
            "-m",
            "e",
            "-M",
            email,
            "-o",
            output_directory,
            "-e",
            output_directory,
        ]

        # Submit the command
        process_echo = subprocess.Popen(["echo", dummy_command], stdout=subprocess.PIPE)
        process_qsub = subprocess.Popen(
            qsub_command,
            stdin=process_echo.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    elif hpc_platform == "slurm":
        log_file = os.path.join(output_directory, f"{job_name}.%j.out")
        err_file = os.path.join(output_directory, f"{job_name}.%j.err")
        qsub_command = [
            "sbatch",
            "--partition",
            queue,
            f"--qos={config.SLURM_QOS}",
            "--job-name",
            job_name,
            "--mail-type=END,FAIL",
            "--mail-user=" + email,
            "--output=" + log_file,
            "--error=" + err_file,
        ]

        # Create a temporary Slurm job script
        with tempfile.NamedTemporaryFile(
            delete=False, mode="w", suffix=".sh"
        ) as temp_script:
            temp_script.write("#!/bin/bash\n")
            temp_script.write(dummy_command + "\n")
            script_name = temp_script.name

        # Make script executable
        os.chmod(script_name, 0o755)

        # Submit the script
        process_qsub = subprocess.Popen(
            qsub_command + [script_name],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    else:
        raise ValueError(f"Unsupported HPC platform: {hpc_platform}")

    submit_out, submit_err = process_qsub.communicate()

    # Remove the temporary Slurm job script
    if hpc_platform == "slurm" and os.path.exists(script_name):
        os.remove(script_name)

    # Get the current time for notification
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if process_qsub.returncode != 0:
        print(
            "Failed to trigger the email notification "
            f"(job submission exit code {process_qsub.returncode}).\n"
            f"\tstdout: {submit_out.decode().strip()}\n"
            f"\tstderr: {submit_err.decode().strip()}"
        )
        return

    # Successful submission does not guarantee job completion or email delivery
    job_id = submit_out.decode().strip().split()[-1]
    print(
        f"Job {job_id} queued. "
        f"Email notification requested for '{job_name}' "
        f"to {email} at {current_time}."
    )


def convert_to_hpc_job_name(text):
    """Replace unsupported job name characters with underscores."""
    return re.sub(r"[^a-zA-Z0-9._-]", "_", text)
