"""Degeneracy-aware handheld SLAM prototype (synthetic, 2-D)."""
from .core import (generate_scene, detect_degeneracy, build_edges,
                   optimize_pose_graph, ate_rpe, run_experiment)
__all__ = ["generate_scene", "detect_degeneracy", "build_edges",
           "optimize_pose_graph", "ate_rpe", "run_experiment"]
