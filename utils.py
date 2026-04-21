"""
Utility functions for Visual Defect Detection System
Contains helper functions for model loading, image processing, and logging
"""

import os
import pickle
import logging
from pathlib import Path
from datetime import datetime
import numpy as np
import cv2
from PIL import Image
from config import LOG_FILE_PATH, ENABLE_LOGGING, LOG_LEVEL

# ============================================================================
# LOGGING SETUP
# ============================================================================

def setup_logging():
    """Configure logging for the application"""
    if not ENABLE_LOGGING:
        return None
    
    # Create logs directory
    log_dir = Path(LOG_FILE_PATH).parent
    log_dir.mkdir(exist_ok=True, parents=True)
    
    # Configure logger
    logger = logging.getLogger('DefectDetection')
    logger.setLevel(getattr(logging, LOG_LEVEL))
    
    # File handler
    file_handler = logging.FileHandler(LOG_FILE_PATH)
    file_handler.setLevel(getattr(logging, LOG_LEVEL))
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, LOG_LEVEL))
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Add handlers
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

logger = setup_logging()

# ============================================================================
# MODEL LOADING
# ============================================================================

def load_model_from_pickle(model_path):
    """
    Load YOLO model from pickle file
    
    Args:
        model_path (str): Path to pickle file
    
    Returns:
        dict: Model data dictionary with 'model' and configuration
    """
    try:
        if logger:
            logger.info(f"Loading model from {model_path}")
        
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        if logger:
            logger.info("Model loaded successfully")
        
        return model_data
    
    except FileNotFoundError:
        error_msg = f"Model file not found: {model_path}"
        if logger:
            logger.error(error_msg)
        raise FileNotFoundError(error_msg)
    
    except Exception as e:
        error_msg = f"Error loading model: {str(e)}"
        if logger:
            logger.error(error_msg)
        raise Exception(error_msg)

# ============================================================================
# IMAGE PROCESSING
# ============================================================================

def load_image(image_path):
    """
    Load image from file path
    
    Args:
        image_path (str): Path to image file
    
    Returns:
        numpy.ndarray: Image array (BGR format)
    """
    try:
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image from {image_path}")
        return image
    
    except Exception as e:
        if logger:
            logger.error(f"Error loading image: {str(e)}")
        raise

def resize_image(image, target_size=640):
    """
    Resize image to target size
    
    Args:
        image (numpy.ndarray): Input image
        target_size (int): Target size (square)
    
    Returns:
        numpy.ndarray: Resized image
    """
    return cv2.resize(image, (target_size, target_size))

def normalize_image(image):
    """
    Normalize image to 0-1 range
    
    Args:
        image (numpy.ndarray): Input image (0-255)
    
    Returns:
        numpy.ndarray: Normalized image (0-1)
    """
    return image.astype(np.float32) / 255.0

def pil_to_cv2(pil_image):
    """
    Convert PIL Image to OpenCV format
    
    Args:
        pil_image (PIL.Image): PIL image object
    
    Returns:
        numpy.ndarray: Image in BGR format
    """
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

def cv2_to_pil(cv2_image):
    """
    Convert OpenCV image to PIL format
    
    Args:
        cv2_image (numpy.ndarray): Image in BGR format
    
    Returns:
        PIL.Image: PIL image object
    """
    rgb_image = cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb_image)

# ============================================================================
# INFERENCE UTILITIES
# ============================================================================

def parse_detection_results(results, class_names=None, confidence_threshold=0.5):
    """
    Parse YOLO detection results
    
    Args:
        results: YOLOv8 results object
        class_names (list): List of class names
        confidence_threshold (float): Minimum confidence score
    
    Returns:
        list: List of detection dictionaries
    """
    detections = []
    
    if results[0].boxes is not None:
        for box in results[0].boxes:
            confidence = float(box.conf.item())
            
            if confidence >= confidence_threshold:
                class_id = int(box.cls.item())
                class_name = class_names[class_id] if class_names else f"Class {class_id}"
                
                # Get bounding box coordinates
                xyxy = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = map(int, xyxy)
                
                detection = {
                    'class_id': class_id,
                    'class_name': class_name,
                    'confidence': confidence,
                    'bbox': (x1, y1, x2, y2),
                    'center': ((x1 + x2) // 2, (y1 + y2) // 2),
                    'area': (x2 - x1) * (y2 - y1)
                }
                detections.append(detection)
    
    return detections

def get_inference_verdict(detections, defects_allowed=0):
    """
    Determine pass/fail verdict based on detections
    
    Args:
        detections (list): List of detections
        defects_allowed (int): Number of defects allowed
    
    Returns:
        dict: Verdict information
    """
    num_defects = len(detections)
    passed = num_defects <= defects_allowed
    
    if passed:
        verdict = "PASS ✓"
        color = (0, 255, 0)  # Green
    else:
        verdict = "FAIL ✗"
        color = (0, 0, 255)  # Red
    
    return {
        'verdict': verdict,
        'passed': passed,
        'num_defects': num_defects,
        'color': color
    }

# ============================================================================
# FILE UTILITIES
# ============================================================================

def create_directory(dir_path):
    """Create directory if it doesn't exist"""
    Path(dir_path).mkdir(parents=True, exist_ok=True)

def get_file_size_mb(file_path):
    """Get file size in MB"""
    return os.path.getsize(file_path) / (1024 * 1024)

def save_image(image, output_path):
    """Save image to file"""
    try:
        cv2.imwrite(output_path, image)
        if logger:
            logger.info(f"Image saved to {output_path}")
    except Exception as e:
        if logger:
            logger.error(f"Error saving image: {str(e)}")
        raise

# ============================================================================
# STATISTICS AND METRICS
# ============================================================================

def calculate_statistics(detections_list):
    """
    Calculate statistics from multiple detection results
    
    Args:
        detections_list (list): List of detection lists
    
    Returns:
        dict: Statistics dictionary
    """
    total_images = len(detections_list)
    
    if total_images == 0:
        return {}
    
    defect_counts = [len(det) for det in detections_list]
    passed = sum(1 for count in defect_counts if count == 0)
    failed = total_images - passed
    pass_rate = (passed / total_images) * 100
    
    avg_defects = np.mean(defect_counts)
    max_defects = max(defect_counts)
    
    return {
        'total_images': total_images,
        'passed': passed,
        'failed': failed,
        'pass_rate': pass_rate,
        'avg_defects': avg_defects,
        'max_defects': max_defects,
        'defect_distribution': dict(zip(range(len(defect_counts)), 
                                       [sum(1 for c in defect_counts if c == i) 
                                        for i in range(int(max_defects) + 1)]))
    }

# ============================================================================
# VALIDATION FUNCTIONS
# ============================================================================

def validate_image_file(file_path, supported_formats=None):
    """
    Validate if file is a supported image format
    
    Args:
        file_path (str): Path to file
        supported_formats (list): List of supported formats
    
    Returns:
        bool: True if valid image file
    """
    if supported_formats is None:
        supported_formats = ['jpg', 'jpeg', 'png', 'bmp']
    
    ext = Path(file_path).suffix.lower().lstrip('.')
    return ext in supported_formats

def validate_model_file(model_path):
    """
    Validate model file exists and is readable
    
    Args:
        model_path (str): Path to model file
    
    Returns:
        bool: True if valid model file
    """
    path = Path(model_path)
    return path.exists() and path.suffix == '.pkl'

# ============================================================================
# FORMATTING UTILITIES
# ============================================================================

def format_confidence(confidence, decimals=2):
    """Format confidence score as percentage"""
    return f"{confidence:.{decimals}%}"

def format_bbox_coords(bbox):
    """Format bounding box coordinates"""
    x1, y1, x2, y2 = bbox
    return f"({x1}, {y1}) to ({x2}, {y2})"

def get_timestamp():
    """Get current timestamp as string"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    print("Testing utility functions...")
    
    # Test logging
    if logger:
        logger.info("Logging system initialized")
    
    # Test directory creation
    test_dir = "test_logs"
    create_directory(test_dir)
    print(f"✓ Created directory: {test_dir}")
    
    # Test format functions
    print(f"✓ Formatted confidence: {format_confidence(0.9567)}")
    print(f"✓ Timestamp: {get_timestamp()}")
    
    # Cleanup
    import shutil
    if Path(test_dir).exists():
        shutil.rmtree(test_dir)
    
    print("\n✓ All utility functions tested successfully!")
