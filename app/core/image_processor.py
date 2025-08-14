"""
Advanced image processing utilities, refactored for efficiency, robustness,
and modern best practices.
"""

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageEnhance, ExifTags
from typing import Tuple, Optional, Dict, Any, List, Union
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class ImageProcessor:
    """A robust class for image processing tasks related to computer vision pipelines."""
    
    SUPPORTED_FORMATS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize the image processor with configuration.
        
        Args:
            config: A dictionary with processing parameters.
        """
        config = config or {}
        self.max_size = config.get('max_size', (1920, 1080))
        self.quality = config.get('quality', 95)

    def load_image(self, image_path: Union[str, Path]) -> Optional[np.ndarray]:
        """Loads an image from a file path, automatically handling EXIF orientation.
        
        This method is more efficient as it opens the file only once to read
        the image data and its EXIF orientation.
        
        Args:
            image_path: The path to the image file.
            
        Returns:
            The loaded image as a BGR numpy array, or None if loading fails.
        """
        try:
            image_path = Path(image_path)
            if not image_path.exists():
                logger.error(f"Image file not found: {image_path}")
                return None
            if image_path.suffix.lower() not in self.SUPPORTED_FORMATS:
                logger.error(f"Unsupported image format: {image_path.suffix}")
                return None
            
            # --- IMPROVEMENT: Use Pillow to open, handle EXIF, then convert ---
            with Image.open(image_path) as pil_image:
                # Use ImageOps to automatically apply EXIF orientation
                oriented_image = ImageOps.exif_transpose(pil_image)
                
                # Ensure image is in RGB before converting to OpenCV format
                rgb_image = oriented_image.convert('RGB')
                
                # Convert from Pillow's RGB to OpenCV's BGR format
                image = cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2BGR)

            logger.info(f"Successfully loaded and oriented image: {image_path} ({image.shape})")
            return image
            
        except Exception as e:
            logger.error(f"Failed to load image {image_path}: {e}")
            return None
    
    def save_image(self, image: np.ndarray, output_path: Union[str, Path], 
                   quality: Optional[int] = None) -> bool:
        """Saves a numpy array as an image file.
        
        Args:
            image: The image (as a numpy array) to save.
            output_path: The path where the image will be saved.
            quality: The quality for JPEG compression (1-100).
            
        Returns:
            True if saved successfully, False otherwise.
        """
        try:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            ext = output_path.suffix.lower()
            if ext in {'.jpg', '.jpeg'}:
                params = [cv2.IMWRITE_JPEG_QUALITY, quality or self.quality]
            elif ext == '.png':
                # PNG compression is 0-9, where 9 is max compression
                params = [cv2.IMWRITE_PNG_COMPRESSION, 9]
            else:
                params = []
                
            cv2.imwrite(str(output_path), image, params)
            logger.info(f"Saved image to {output_path}")
            return True
        except Exception as e:
            logger.error(f"Error saving image to {output_path}: {e}")
            return False
    
    def resize_image(self, image: np.ndarray, target_size: Tuple[int, int], 
                   maintain_aspect: bool = True) -> np.ndarray:
        """Resizes an image, with intelligent interpolation and padding.
        
        Args:
            image: The input image as a numpy array.
            target_size: The target (width, height) for the output.
            maintain_aspect: If True, pads the image to the target size; otherwise, stretches it.
            
        Returns:
            The resized image.
        """
        try:
            h, w = image.shape[:2]
            target_w, target_h = target_size
            
            if not maintain_aspect:
                return cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)

            # --- IMPROVEMENT: Simplified aspect ratio logic ---
            scale = min(target_w / w, target_h / h)
            new_w, new_h = int(w * scale), int(h * scale)

            # --- IMPROVEMENT: Adaptive interpolation ---
            interp = cv2.INTER_LANCZOS4 if scale > 1.0 else cv2.INTER_AREA
            resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
            
            # --- IMPROVEMENT: Robust padding for both grayscale and color ---
            if len(image.shape) == 3: # Color
                canvas = np.zeros((target_h, target_w, image.shape[2]), dtype=np.uint8)
            else: # Grayscale
                canvas = np.zeros((target_h, target_w), dtype=np.uint8)
            
            y_offset = (target_h - new_h) // 2
            x_offset = (target_w - new_w) // 2
            canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
            
            return canvas
        except Exception as e:
            logger.error(f"Error resizing image: {e}")
            return image

    def enhance_image(self, image: np.ndarray, brightness: float = 1.0, 
                      contrast: float = 1.0, saturation: float = 1.0) -> np.ndarray:
        """Enhances image brightness, contrast, and saturation.
        
        Args:
            image: The BGR input image.
            brightness, contrast, saturation: Enhancement factors (1.0 = no change).
            
        Returns:
            The enhanced BGR image.
        """
        try:
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            
            if brightness != 1.0:
                pil_image = ImageEnhance.Brightness(pil_image).enhance(brightness)
            if contrast != 1.0:
                pil_image = ImageEnhance.Contrast(pil_image).enhance(contrast)
            # --- IMPROVEMENT: Skip saturation for grayscale images ---
            if saturation != 1.0 and pil_image.mode != 'L':
                pil_image = ImageEnhance.Color(pil_image).enhance(saturation)
            
            return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        except Exception as e:
            logger.error(f"Error enhancing image: {e}")
            return image

    def preprocess_for_detection(self, image: np.ndarray) -> np.ndarray:
        """Prepares an image for optimal face detection.
        
        This involves resizing and applying CLAHE for better contrast.
        
        Args:
            image: Input image.
            
        Returns:
            Preprocessed image.
        """
        try:
            if image.shape[1] > self.max_size[0] or image.shape[0] > self.max_size[1]:
                image = self.resize_image(image, self.max_size)
            
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l_enhanced = clahe.apply(l)
            lab_enhanced = cv2.merge([l_enhanced, a, b])
            
            return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
        except Exception as e:
            logger.error(f"Error in preprocessing for detection: {e}")
            return image

    def extract_metadata(self, image_path: Union[str, Path]) -> Dict[str, Any]:
        """Extracts and sanitizes file and EXIF metadata from an image.
        
        Args:
            image_path: Path to the image file.
            
        Returns:
            A dictionary containing sanitized metadata.
        """
        try:
            image_path = Path(image_path)
            stat = image_path.stat()
            metadata = {
                'filename': image_path.name, 'filepath': str(image_path),
                'filesize': stat.st_size, 'modified': stat.st_mtime
            }
            
            with Image.open(image_path) as pil_image:
                metadata.update({'format': pil_image.format, 'mode': pil_image.mode, 'size': pil_image.size})
                
                exif = pil_image.getexif()
                if exif:
                    metadata['exif'] = {
                        ExifTags.TAGS.get(tag, tag): self._sanitize_exif_value(val)
                        for tag, val in exif.items()
                    }
            return metadata
        except Exception as e:
            logger.error(f"Error extracting metadata from {image_path}: {e}")
            return {'error': str(e)}

    def _sanitize_exif_value(self, value: Any) -> Any:
        """--- NEW: Helper to make EXIF data JSON-serializable ---"""
        if isinstance(value, bytes):
            return value.decode(errors='replace')
        # Add other type conversions if necessary (e.g., for specific Enum types)
        return value

    def validate_image(self, image: np.ndarray) -> bool:
        """Performs a series of checks to validate an image for processing."""
        if image is None or image.size == 0: return False
        if len(image.shape) not in [2, 3]: return False
        if len(image.shape) == 3 and image.shape[2] not in [1, 3, 4]: return False
        if image.shape[0] < 10 or image.shape[1] < 10: return False
        return True

    def create_thumbnail(self, image: np.ndarray, size: Tuple[int, int] = (150, 150)) -> np.ndarray:
        """Creates a thumbnail with a maintained aspect ratio."""
        return self.resize_image(image, size, maintain_aspect=True)

    @staticmethod
    def get_supported_formats() -> List[str]:
        """Returns a list of supported image file extensions."""
        return list(ImageProcessor.SUPPORTED_FORMATS)
