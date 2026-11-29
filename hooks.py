import logging
import os
from datetime import datetime

from src import notifier, utils


def on_task_failure(task, product, data_type, chain, species):
    """Called when a task fails."""
    pipeline_job_name = utils.get_current_hpc_pipeline_run_name(
        data_type, chain, species
    )
    notebook_path = product.get("nb", "unknown notebook")

    error_message = (
        f"Task '{task.name}' in {pipeline_job_name} failed at {datetime.now()}.\n"
        f"Partially executed notebook can be found in {notebook_path}."
    )
    print(error_message)
    logging.error(error_message)

    notifier_error_message = f"task_failed_{task.name}_in_{pipeline_job_name}"
    notifier.send_notification(notifier_error_message)


def on_task_finish(task):
    """Called after a task finishes."""
    info_message = f"Task '{task.name}' finished successfully at {datetime.now()}."
    print(info_message)
    logging.info(info_message)


def on_pipeline_failure(traceback, data_type, chain, species):
    """Called when the pipeline fails."""
    pipeline_job_name = utils.get_current_hpc_pipeline_run_name(
        data_type, chain, species
    )
    error_message = (
        f"Pipeline failed in HPC job '{pipeline_job_name}' at {datetime.now()}.\n"
        "Check logs for details."
    )
    print(error_message)
    logging.error(error_message)

    notifier_error_message = f"pipeline_failed_in_{pipeline_job_name}"
    notifier.send_notification(notifier_error_message)


def on_pipeline_finish(dag, report, data_type, chain, species):
    """Called when the entire pipeline finishes successfully."""
    pipeline_job_name = utils.get_current_hpc_pipeline_run_name(
        data_type, chain, species
    )
    info_message = (
        f"Pipeline completed successfully in HPC job '{pipeline_job_name}' "
        f"at {datetime.now()}."
    )
    print(info_message)
    logging.info(info_message)

    send_finish_email = os.environ.get("PLOOMBER_SEND_FINISH_EMAIL", "True") == "True"
    if send_finish_email:
        notifier_success_message = (
            f"pipeline_completed_successfully_in_{pipeline_job_name}"
        )
        notifier.send_notification(notifier_success_message)
