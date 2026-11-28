"""Algebraic Gram feasibility and spectral branch-and-bound for the
Hadamard maximal determinant problem.

Companion package for the preprint *Algebraic Gram Feasibility and
Spectral Branch-and-Bound for the Hadamard Maximal Determinant Problem*.
"""

from hadamard_maxdet.verifier import Verdict, integer_determinant, upper_bound, verify

__all__ = [
    "Verdict",
    "verify",
    "integer_determinant",
    "upper_bound",
]

__version__ = "1.0.2"
