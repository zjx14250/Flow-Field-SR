from basicsr.utils.registry import MODEL_REGISTRY
from .flow_sr_model import FlowSRModel
from .swinir_model import SwinIRModel


@MODEL_REGISTRY.register()
class SwinIRFlowModel(SwinIRModel, FlowSRModel):
    """SwinIR model for flow field data.

    Inherits:
    - SwinIRModel: test() method with window padding for SwinIR
    - FlowSRModel: nondist_validation() for flow field metrics (float64, no clamp/uint8)

    Usage:
        In config file, set model_type: SwinIRFlowModel
    """
    pass
