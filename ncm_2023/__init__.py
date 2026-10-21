"""Public interface for the QPRP exact-enumeration algorithms."""

from .ncm_2023 import NCMResult, NCMStatistics, ncm_2023
from .factorial_instances import (
    ControlledQPRInstance,
    FactorialCell,
    generate_controlled_qpr_instance,
    iter_factorial_cells,
)
from .random_instances import RandomQPRInstance, generate_random_qpr_instance
from .rala_b import RALABResult, RALABStatistics, rala_b
from .rala_c import RALACResult, RALACStatistics, rala_c
from .rala_q import RALAQResult, RALAQStatistics, rala_q

__all__ = [
    "NCMResult",
    "NCMStatistics",
    "ControlledQPRInstance",
    "FactorialCell",
    "RandomQPRInstance",
    "RALABResult",
    "RALABStatistics",
    "RALACResult",
    "RALACStatistics",
    "RALAQResult",
    "RALAQStatistics",
    "generate_random_qpr_instance",
    "generate_controlled_qpr_instance",
    "iter_factorial_cells",
    "ncm_2023",
    "rala_b",
    "rala_c",
    "rala_q",
]
