from basicsr.utils.registry import MODEL_REGISTRY
from basicsr.models.flow_sr_model import FlowSRModel


@MODEL_REGISTRY.register()
class VFSFlowModel(FlowSRModel):
    '''VFS model for flow field data.
    
    Inherits from FlowSRModel to get proper flow field validation
    (float64 numpy arrays, no clamp/uint8 conversion).
    '''
    pass
