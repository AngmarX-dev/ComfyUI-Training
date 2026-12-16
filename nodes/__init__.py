from .dataset_nodes import CTScanDataset, CTValidateDataset, CTLoadTextDataset, CTLoadTrainingManifest
from .training_nodes import CTTrainingConfig, CTEnvironmentInfo, CTSaveTrainingManifest

NODE_CLASS_MAPPINGS = {
    "CTScanDataset": CTScanDataset,
    "CTValidateDataset": CTValidateDataset,
    "CTLoadTextDataset": CTLoadTextDataset,
    "CTLoadTrainingManifest": CTLoadTrainingManifest,
    "CTTrainingConfig": CTTrainingConfig,
    "CTEnvironmentInfo": CTEnvironmentInfo,
    "CTSaveTrainingManifest": CTSaveTrainingManifest,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "CTScanDataset": "CT Scan Dataset",
    "CTValidateDataset": "CT Validate Dataset",
    "CTLoadTextDataset": "CT Load Text Dataset",
    "CTLoadTrainingManifest": "CT Load Training Manifest",
    "CTTrainingConfig": "CT Training Config",
    "CTEnvironmentInfo": "CT Environment Info",
    "CTSaveTrainingManifest": "CT Save Training Manifest",
}