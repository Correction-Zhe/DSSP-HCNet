from .model import (
    DSSP,
    DSSPHCNet,
    HierarchicalColumnToLocalStage,
    MSCC_RWCA,
    build_dssp_hcnet,
)


def count_params(model):
    """Return the number of trainable and non-trainable parameters."""
    return sum(p.numel() for p in model.parameters())


__all__ = [
    "DSSP",
    "DSSPHCNet",
    "HierarchicalColumnToLocalStage",
    "MSCC_RWCA",
    "build_dssp_hcnet",
    "count_params",
]
