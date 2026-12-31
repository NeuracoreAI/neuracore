"""Optional images, series, and plot labels a code policy check may attach."""

from __future__ import annotations

import base64
import json
import math
import os
from typing import Any

from neuracore_types.code_policy.check_figures import (
    MAX_CHECK_FIGURE_BYTES,
    MAX_CHECK_FIGURES,
    MAX_CHECK_SERIES,
    MAX_CHECK_SERIES_POINTS,
    MAX_FIGURES_PER_CHECK,
    check_figure_bytes,
    decode_check_figure,
    valid_check_figure_path,
)


def figure_paths(report_text: str) -> list[str]:
    """Valid figure paths named in a fit report, in order.

    Args:
        report_text: The fit_report.json text. Invalid JSON yields no paths.

    Returns:
        At most ``MAX_CHECK_FIGURES`` paths under checks/.
    """
    try:
        payload = json.loads(report_text)
    except json.JSONDecodeError:
        return []
    checks = payload.get("checks") if isinstance(payload, dict) else None
    if not isinstance(checks, dict):
        return []
    paths: list[str] = []
    for row in checks.values():
        if not isinstance(row, dict):
            continue
        listed = row.get("figures")
        if not isinstance(listed, list):
            continue
        for item in listed:
            if (
                isinstance(item, str)
                and valid_check_figure_path(item)
                and item not in paths
            ):
                paths.append(item)
            if len(paths) >= MAX_CHECK_FIGURES:
                return paths
    return paths


def read_check_figures(workspace: str, report_text: str) -> dict[str, str]:
    """Load the figures a report names.

    A missing file, a path outside the workspace, or bytes that are not a
    small PNG or JPEG are skipped.

    Args:
        workspace: Directory the checker wrote.
        report_text: The fit_report.json text.

    Returns:
        Base64 image bytes keyed by the checks/ path.
    """
    loaded: dict[str, str] = {}
    root = os.path.realpath(workspace)
    for relative in figure_paths(report_text):
        if len(loaded) >= MAX_CHECK_FIGURES:
            break
        candidate = os.path.realpath(os.path.join(root, relative))
        try:
            if os.path.commonpath([root, candidate]) != root:
                continue
        except ValueError:
            continue
        if not os.path.isfile(candidate):
            continue
        try:
            with open(candidate, "rb") as handle:
                raw = handle.read(MAX_CHECK_FIGURE_BYTES + 1)
        except OSError:
            continue
        if not check_figure_bytes(relative, raw):
            continue
        loaded[relative] = base64.b64encode(raw).decode("ascii")
    return loaded


def figures_from_payload(value: Any) -> dict[str, str]:
    """Keep the image entries in a bridge figures map.

    Args:
        value: The figures object from a bridge reply.

    Returns:
        Base64 image bytes keyed by a checks/ path.
    """
    if not isinstance(value, dict):
        return {}
    kept: dict[str, str] = {}
    for path, encoded in value.items():
        if len(kept) >= MAX_CHECK_FIGURES:
            break
        if not isinstance(path, str) or not isinstance(encoded, str):
            continue
        if decode_check_figure(path, encoded) is None:
            continue
        kept[path] = encoded
    return kept


def clean_check(row: dict) -> dict:
    """Copy a check, keeping only a short note and valid optional evidence.

    Args:
        row: One check that already has a bool ``passed`` and a str ``note``.

    Returns:
        The check the console stores. Invalid figures, series, and plot labels
        are omitted.
    """
    cleaned: dict[str, Any] = {"passed": row["passed"], "note": row["note"]}
    figures = _clean_figures(row.get("figures"))
    if figures:
        cleaned["figures"] = figures
    series = _clean_series(row.get("series"))
    if series:
        cleaned["series"] = series
    plot = _clean_plot(row.get("plot"))
    if plot:
        cleaned["plot"] = plot
    return cleaned


def attach_figures(report: dict, figures: dict[str, str]) -> dict[str, str]:
    """Keep the figures the report names and that decode as images.

    Paths with no image are removed from the report. The report is updated
    in place.

    Args:
        report: A parsed fit report whose checks were cleaned.
        figures: Base64 bytes keyed by path. Entries the report does not name
            are ignored.

    Returns:
        The figures that remain, keyed by path.
    """
    kept: dict[str, str] = {}
    checks = report.get("checks")
    if not isinstance(checks, dict):
        return kept
    for row in checks.values():
        if not isinstance(row, dict):
            continue
        listed = row.get("figures")
        if not isinstance(listed, list):
            continue
        present: list[str] = []
        for path in listed:
            if not isinstance(path, str) or path in present:
                continue
            if path in kept:
                present.append(path)
                continue
            if len(kept) >= MAX_CHECK_FIGURES:
                continue
            encoded = figures.get(path)
            if not isinstance(encoded, str):
                continue
            if decode_check_figure(path, encoded) is None:
                continue
            kept[path] = encoded
            present.append(path)
        if present:
            row["figures"] = present
        else:
            row.pop("figures", None)
    return kept


def _clean_figures(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    paths: list[str] = []
    for item in value:
        if len(paths) >= MAX_FIGURES_PER_CHECK:
            break
        if (
            isinstance(item, str)
            and valid_check_figure_path(item)
            and item not in paths
        ):
            paths.append(item)
    return paths


def _clean_plot(value: Any) -> dict[str, str]:
    """Keep a short title and axis labels for a check's series chart."""
    if not isinstance(value, dict):
        return {}
    cleaned: dict[str, str] = {}
    for key in ("title", "x", "y"):
        text = value.get(key)
        if not isinstance(text, str):
            continue
        text = " ".join(text.split())
        if text and len(text) <= 160:
            cleaned[key] = text
    return cleaned


def _clean_series(value: Any) -> dict[str, list[float]]:
    if not isinstance(value, dict):
        return {}
    cleaned: dict[str, list[float]] = {}
    for name, points in value.items():
        if len(cleaned) >= MAX_CHECK_SERIES:
            break
        if not isinstance(name, str) or not name or len(name) > 80:
            continue
        if not isinstance(points, list) or not points:
            continue
        if len(points) > MAX_CHECK_SERIES_POINTS:
            continue
        numbers: list[float] = []
        usable = True
        for point in points:
            if isinstance(point, bool) or not isinstance(point, (int, float)):
                usable = False
                break
            number = float(point)
            if not math.isfinite(number):
                usable = False
                break
            numbers.append(number)
        if usable:
            cleaned[name] = numbers
    return cleaned
