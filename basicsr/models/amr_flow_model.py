from basicsr.utils.registry import MODEL_REGISTRY
from .flow_sr_model import FlowSRModel


@MODEL_REGISTRY.register()
class AMRFlowModel(FlowSRModel):
    """AMR Transformer model for flow field super-resolution.

    Inherits FlowSRModel to ensure:
    - Validation uses float64 numpy arrays without clamp/uint8 conversion
    - Metrics are computed in physical space when denormalize_metrics=True
    - Proper handling of negative values in flow field data
    """
    pass
