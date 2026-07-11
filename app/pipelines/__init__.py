"""Pipelines: orchestrated multi-stage data flows."""

from app.pipelines.core_pipeline import PipelineResult, run_pipeline

__all__ = ["PipelineResult", "run_pipeline"]
