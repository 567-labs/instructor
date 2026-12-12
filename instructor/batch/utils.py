"""Utility functions for batch processing."""

from __future__ import annotations

from collections.abc import Iterable

from .models import BatchError, BatchSuccess, T


def filter_successful(results: Iterable[BatchSuccess[T] | BatchError]) -> list[BatchSuccess[T]]:
    """Filter to only successful results"""
    return [r for r in results if r.success]


def filter_errors(results: Iterable[BatchSuccess[T] | BatchError]) -> list[BatchError]:
    """Filter to only error results"""
    return [r for r in results if not r.success]


def extract_results(results: Iterable[BatchSuccess[T] | BatchError]) -> list[T]:
    """Extract just the result objects from successful results"""
    return [r.result for r in results if r.success]


def get_results_by_custom_id(
    results: Iterable[BatchSuccess[T] | BatchError],
) -> dict[str, BatchSuccess[T] | BatchError]:
    """Create a dictionary mapping custom_id to results"""
    return {r.custom_id: r for r in results}
