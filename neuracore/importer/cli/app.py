"""Typer CLI for the Neuracore dataset importer."""

from __future__ import annotations

import logging
from pathlib import Path

import typer

from neuracore.importer.core.exceptions import (
    CLIError,
    ConfigLoadError,
    DatasetDetectionError,
    DatasetOperationError,
    ImporterError,
)
from neuracore.importer.core.utils import parse_storage_size
from neuracore.importer.importer import _run_import

app = typer.Typer(
    add_completion=False, help="Neuracore dataset import command line interface."
)


@app.command("import")
def import_dataset(
    dataset_config: Path = typer.Option(
        ...,
        "--dataset-config",
        "-c",
        exists=True,
        readable=True,
        dir_okay=False,
        help="Path to dataset configuration file (YAML or JSON).",
    ),
    dataset_dir: Path = typer.Option(
        ...,
        "--dataset-dir",
        "-d",
        exists=True,
        file_okay=False,
        help="Path to the dataset directory.",
    ),
    robot_dir: Path | None = typer.Option(
        None,
        "--robot-dir",
        "-r",
        exists=True,
        file_okay=False,
        help=(
            "Directory containing robot description files (.urdf/.xml/.mjcf). "
            "Optional: omit it for datasets with no URDF/MJCF, and robot "
            "information is left unpopulated."
        ),
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Delete the dataset before importing if it already exists.",
    ),
    shared: bool = typer.Option(
        False,
        "--shared",
        help=(
            "Create the output dataset as shared "
            "(only available for administrators)."
        ),
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Perform a dry run without logging data to Neuracore.",
    ),
    skip_on_error: str = typer.Option(
        "episode",
        "--skip-on-error",
        case_sensitive=False,
        help=(
            "Error handling strategy: "
            "'episode' skips the failed episode; "
            "'step' skips only the failing step; "
            "'all' aborts on first error."
        ),
    ),
    no_validation_warnings: bool = typer.Option(
        False,
        "--no-validation-warnings",
        help="Suppress warning messages from data validation.",
    ),
    max_workers: int = typer.Option(
        1,
        "--max-workers",
        help="Maximum number of worker processes to use.",
        min=1,
    ),
    random_sample: int | None = typer.Option(
        None,
        "--random-sample",
        help=(
            "If set, import only this many episodes chosen at random for "
            "sampling. A rerun samples the same episodes."
        ),
        min=1,
    ),
    new_session: str | None = typer.Option(
        None,
        "--new-session",
        metavar="LABEL",
        help=(
            "Import into a new import session with this label instead of "
            "resuming an earlier import of the same episodes."
        ),
    ),
    storage_limit: str = typer.Option(
        "5gb",
        "--storage-limit",
        help=(
            "Pause import when disk usage reaches this limit. "
            "Accepts size with unit: kb, mb, gb (e.g. 10gb, 500mb). "
            "[default: 5gb]"
        ),
    ),
    debug_target_ee_frame: str | None = typer.Option(
        None,
        "--debug-target-ee-frame",
        help=(
            "If provided, log JOINT_TARGET_POSITIONS as "
            "END_EFFECTOR_TARGET_POSES using this end-effector frame name."
        ),
    ),
    skip_joint_targets_matching_next_state: bool = typer.Option(
        False,
        "--skip-joint-targets-matching-next-state",
        help=(
            "Skip importing JOINT_TARGET_POSITIONS when they match the next "
            "step's joint positions. Use this for datasets whose actions are "
            "copies of the next observation rather than commanded targets. "
            "By default, mapped joint target positions are imported."
        ),
    ),
) -> None:
    """Import a dataset into Neuracore using the provided configuration."""
    try:
        storage_limit_bytes = parse_storage_size(storage_limit)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    try:
        _run_import(
            dataset_config=dataset_config,
            dataset_dir=dataset_dir,
            robot_dir=robot_dir,
            overwrite=overwrite,
            shared=shared,
            dry_run=dry_run,
            skip_on_error=skip_on_error,
            suppress_validation_warnings=no_validation_warnings,
            max_workers=max_workers,
            random_sample=random_sample,
            storage_limit=storage_limit_bytes,
            debug_target_ee_frame=debug_target_ee_frame,
            new_session=new_session,
            skip_joint_targets_matching_next_state=(
                skip_joint_targets_matching_next_state
            ),
        )
    except (
        CLIError,
        ConfigLoadError,
        DatasetOperationError,
        DatasetDetectionError,
    ) as exc:
        logging.getLogger(__name__).error("%s", exc)
        raise typer.Exit(code=1) from exc
    except ImporterError as exc:
        logging.getLogger(__name__).error("%s", exc)
        raise typer.Exit(code=1) from exc
    except Exception:
        logging.getLogger(__name__).exception("Unexpected error during dataset import.")
        raise typer.Exit(code=1) from None


def main() -> None:
    """CLI entrypoint for the dataset importer."""
    app()


if __name__ == "__main__":
    main()
