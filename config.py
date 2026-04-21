"""
Configuration file for Visual Defect Detection System
Adjust these parameters to customize the application behavior
"""

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

# Path to the trained model pickle file
MODEL_PATH = "models/yolov8_defect_detector.pkl"

# Model parameters
CONFIDENCE_THRESHOLD = 0.5  # Default confidence threshold (0.0 - 1.0)
IOU_THRESHOLD = 0.5         # Intersection over Union threshold for NMS
INPUT_IMAGE_SIZE = 640      # YOLOv8 input size (640x640)

# Class definitions
CLASSES = {
    0: "Good",
    1: "Defective"
}

CLASS_COLORS = {
    "good": (0, 255, 0),      # Green for good products
    "defective": (0, 0, 255)   # Red for defective products
}

# ============================================================================
# APPLICATION CONFIGURATION
# ============================================================================

# Page title and icon
PAGE_TITLE = "Manufacturing Defect Detection"
PAGE_ICON = "🔍"
LAYOUT = "wide"

# Maximum file upload size (in MB)
MAX_FILE_SIZE = 50

# Supported image formats
SUPPORTED_FORMATS = ['jpg', 'jpeg', 'png', 'bmp']

# ============================================================================
# INFERENCE CONFIGURATION
# ============================================================================

# Device selection ('cuda' for GPU, 'cpu' for CPU)
# Set to 'auto' to automatically detect available device
DEVICE = 'auto'

# Batch size for inference
BATCH_SIZE = 1

# Verbose output during inference
VERBOSE = False

# ============================================================================
# BATCH PROCESSING CONFIGURATION
# ============================================================================

# Maximum number of images for batch processing
MAX_BATCH_IMAGES = 50

# Show progress bar for batch processing
SHOW_PROGRESS_BAR = True

# ============================================================================
# PASS/FAIL THRESHOLDS
# ============================================================================

# A product passes QC if:
# - Number of defects detected = 0
# - OR (if defects allowed) average confidence < PASS_CONFIDENCE_THRESHOLD

DEFECTS_ALLOWED = 0  # Set to 0 for zero-tolerance, >0 to allow minor defects
PASS_CONFIDENCE_THRESHOLD = 0.3  # Min confidence to consider as defect

# ============================================================================
# DISPLAY CONFIGURATION
# ============================================================================

# Show bounding boxes in inference output
SHOW_BOUNDING_BOXES = True

# Show confidence scores on bounding boxes
SHOW_CONFIDENCE_SCORES = True

# Bounding box thickness
BBOX_THICKNESS = 2

# Font size for labels
FONT_SIZE = 0.6

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

# Enable detailed logging
ENABLE_LOGGING = True

# Log file path
LOG_FILE_PATH = "logs/defect_detection.log"

# Log level ('DEBUG', 'INFO', 'WARNING', 'ERROR')
LOG_LEVEL = 'INFO'

# ============================================================================
# STREAMLIT CONFIGURATION
# ============================================================================

# Server configuration
SERVER_PORT = 8501
SERVER_ADDRESS = "localhost"
SERVER_HEADLESS = False

# Caching configuration
CACHE_MAX_ENTRIES = 32
CACHE_TTL = 3600

# Theme
THEME_PRIMARY_COLOR = "#1f77b4"
THEME_BACKGROUND_COLOR = "#f0f2f6"
THEME_SECONDARY_BACKGROUND_COLOR = "#e8eef2"

# ============================================================================
# DATASET CONFIGURATION (for training)
# ============================================================================

# MVTec dataset configuration
DATASET_NAME = "ipythonx/mvtec-ad"
DATASET_PATH = "data/mvtec_ad"
PREPARED_DATA_PATH = "data/mvtec_yolo"

# Data split ratios
TRAIN_RATIO = 0.8
VAL_RATIO = 0.2

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================

# Training parameters
EPOCHS = 50
BATCH_SIZE_TRAIN = 16
LEARNING_RATE = 0.01
MOMENTUM = 0.937
WEIGHT_DECAY = 0.0005
WARMUP_EPOCHS = 3
PATIENCE = 10

# Model selection
MODEL_TYPE = "yolov8n"  # yolov8n (nano), yolov8s (small), yolov8m (medium)

# Augmentation parameters
AUGMENTATION = {
    'flipud': 0.5,
    'fliplr': 0.5,
    'mosaic': 1.0,
    'hsv_h': 0.015,
    'hsv_s': 0.7,
    'hsv_v': 0.4,
}

# Training output paths
MODELS_OUTPUT_PATH = "models/defect_detection"
TRAINING_PROJECT_NAME = "yolov8n_mvtec"

# ============================================================================
# PERFORMANCE TARGETS
# ============================================================================

# Expected model performance (for validation)
TARGET_PRECISION = 0.95
TARGET_RECALL = 0.90
TARGET_MAP50 = 0.90

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_model_info():
    """Return model information as string"""
    return f"""
    Model Configuration:
    - Type: {MODEL_TYPE}
    - Input Size: {INPUT_IMAGE_SIZE}x{INPUT_IMAGE_SIZE}
    - Confidence Threshold: {CONFIDENCE_THRESHOLD}
    - IoU Threshold: {IOU_THRESHOLD}
    - Classes: {CLASSES}
    """

def get_app_info():
    """Return application information as string"""
    return f"""
    Application Configuration:
    - Page Title: {PAGE_TITLE}
    - Layout: {LAYOUT}
    - Max File Size: {MAX_FILE_SIZE} MB
    - Supported Formats: {', '.join(SUPPORTED_FORMATS)}
    """

def validate_config():
    """Validate configuration parameters"""
    assert 0.0 <= CONFIDENCE_THRESHOLD <= 1.0, "Invalid confidence threshold"
    assert 0.0 <= IOU_THRESHOLD <= 1.0, "Invalid IoU threshold"
    assert BATCH_SIZE > 0, "Batch size must be positive"
    assert EPOCHS > 0, "Epochs must be positive"
    return True

if __name__ == "__main__":
    # Test configuration
    print(get_model_info())
    print(get_app_info())
    print("\nConfiguration validated:", validate_config())
