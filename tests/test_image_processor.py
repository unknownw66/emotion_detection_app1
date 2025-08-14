"""Tests for image processor module"""

import pytest
import numpy as np
import tempfile
import cv2
from pathlib import Path
from PIL import Image

from app.core.image_processor import ImageProcessor


class TestImageProcessor:
    """Test cases for ImageProcessor class"""
    
    @pytest.fixture
    def processor_config(self):
        """Image processor configuration for testing"""
        return {
            'max_size': (1920, 1080),
            'quality': 95
        }
    
    @pytest.fixture
    def image_processor(self, processor_config):
        """Image processor instance for testing"""
        return ImageProcessor(processor_config)
    
    @pytest.fixture
    def test_image(self):
        """Create test image"""
        return np.ones((200, 300, 3), dtype=np.uint8) * 128
    
    @pytest.fixture
    def temp_image_file(self, test_image):
        """Create temporary image file for testing"""
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            cv2.imwrite(tmp.name, test_image)
            yield Path(tmp.name)
            # Cleanup
            Path(tmp.name).unlink(missing_ok=True)
    
    def test_processor_initialization(self, processor_config):
        """Test processor initialization"""
        processor = ImageProcessor(processor_config)
        
        assert processor.config == processor_config
        assert processor.max_size == (1920, 1080)
        assert processor.quality == 95
    
    def test_load_image_valid_file(self, image_processor, temp_image_file):
        """Test loading valid image file"""
        image = image_processor.load_image(temp_image_file)
        
        assert image is not None
        assert isinstance(image, np.ndarray)
        assert len(image.shape) == 3
        assert image.shape[2] == 3  # BGR channels
    
    def test_load_image_nonexistent_file(self, image_processor):
        """Test loading non-existent image file"""
        image = image_processor.load_image("nonexistent_file.jpg")
        
        assert image is None
    
    def test_load_image_unsupported_format(self, image_processor):
        """Test loading unsupported image format"""
        with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as tmp:
            tmp.write(b"not an image")
            tmp.flush()
            
            image = image_processor.load_image(tmp.name)
            
            assert image is None
            
            # Cleanup
            Path(tmp.name).unlink(missing_ok=True)
    
    def test_save_image(self, image_processor, test_image):
        """Test saving image to file"""
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            output_path = tmp.name
        
        try:
            success = image_processor.save_image(test_image, output_path)
            
            assert success is True
            assert Path(output_path).exists()
            
            # Verify saved image can be loaded
            loaded_image = cv2.imread(output_path)
            assert loaded_image is not None
            
        finally:
            Path(output_path).unlink(missing_ok=True)
    
    def test_resize_image_maintain_aspect(self, image_processor, test_image):
        """Test image resizing with aspect ratio maintained"""
        target_size = (150, 150)
        
        resized_image = image_processor.resize_image(test_image, target_size, maintain_aspect=True)
        
        assert resized_image.shape[:2] == target_size[::-1]  # (height, width)
        assert resized_image.shape[2] == 3  # RGB channels
    
    def test_resize_image_no_aspect(self, image_processor, test_image):
        """Test image resizing without maintaining aspect ratio"""
        target_size = (150, 100)
        
        resized_image = image_processor.resize_image(test_image, target_size, maintain_aspect=False)
        
        assert resized_image.shape[:2] == target_size[::-1]  # (height, width)
    
    def test_enhance_image(self, image_processor, test_image):
        """Test image enhancement"""
        enhanced_image = image_processor.enhance_image(
            test_image, 
            brightness=1.2, 
            contrast=1.1, 
            saturation=0.9
        )
        
        assert enhanced_image.shape == test_image.shape
        # Enhanced image should be different from original
        assert not np.array_equal(enhanced_image, test_image)
    
    def test_preprocess_for_detection(self, image_processor, test_image):
        """Test preprocessing for face detection"""
        preprocessed_image = image_processor.preprocess_for_detection(test_image)
        
        assert preprocessed_image.shape == test_image.shape
        assert preprocessed_image.dtype == test_image.dtype
    
    def test_create_thumbnail(self, image_processor, test_image):
        """Test thumbnail creation"""
        thumbnail = image_processor.create_thumbnail(test_image, (100, 100))
        
        assert thumbnail.shape[:2] == (100, 100)
        assert thumbnail.shape[2] == 3
    
    def test_validate_image_valid(self, image_processor, test_image):
        """Test image validation with valid image"""
        assert image_processor.validate_image(test_image) is True
    
    def test_validate_image_none(self, image_processor):
        """Test image validation with None"""
        assert image_processor.validate_image(None) is False
    
    def test_validate_image_empty(self, image_processor):
        """Test image validation with empty array"""
        empty_image = np.array([])
        assert image_processor.validate_image(empty_image) is False
    
    def test_validate_image_wrong_dimensions(self, image_processor):
        """Test image validation with wrong dimensions"""
        wrong_dim_image = np.ones((10, 10, 10, 10))  # 4D array
        assert image_processor.validate_image(wrong_dim_image) is False
    
    def test_validate_image_too_small(self, image_processor):
        """Test image validation with too small image"""
        small_image = np.ones((5, 5, 3), dtype=np.uint8)
        assert image_processor.validate_image(small_image) is False
    
    def test_extract_metadata(self, image_processor, temp_image_file):
        """Test metadata extraction"""
        metadata = image_processor.extract_metadata(temp_image_file)
        
        assert 'filename' in metadata
        assert 'filepath' in metadata
        assert 'filesize' in metadata
        assert 'width' in metadata
        assert 'height' in metadata
        assert 'format' in metadata
        
        assert metadata['filename'] == temp_image_file.name
        assert metadata['filepath'] == str(temp_image_file)
    
    def test_get_supported_formats(self):
        """Test getting supported formats"""
        formats = ImageProcessor.get_supported_formats()
        
        assert isinstance(formats, list)
        assert '.jpg' in formats
        assert '.png' in formats
        assert '.bmp' in formats
        assert all(fmt.startswith('.') for fmt in formats)
    
    def test_large_image_resize(self, image_processor):
        """Test automatic resizing of large images during preprocessing"""
        # Create large image
        large_image = np.ones((3000, 4000, 3), dtype=np.uint8) * 128
        
        processed_image = image_processor.preprocess_for_detection(large_image)
        
        # Should be resized to max_size or smaller
        max_width, max_height = image_processor.max_size
        assert processed_image.shape[1] <= max_width
        assert processed_image.shape[0] <= max_height


def test_image_processor_integration():
    """Integration test for image processor"""
    config = {
        'max_size': (1920, 1080),
        'quality': 90
    }
    
    processor = ImageProcessor(config)
    
    # Create test image
    test_image = np.random.randint(0, 255, (200, 300, 3), dtype=np.uint8)
    
    # Test full workflow
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
        temp_path = tmp.name
    
    try:
        # Save image
        success = processor.save_image(test_image, temp_path)
        assert success
        
        # Load image back
        loaded_image = processor.load_image(temp_path)
        assert loaded_image is not None
        
        # Preprocess image
        processed_image = processor.preprocess_for_detection(loaded_image)
        assert processor.validate_image(processed_image)
        
        # Create thumbnail
        thumbnail = processor.create_thumbnail(processed_image)
        assert thumbnail.shape[:2] == (150, 150)
        
        # Extract metadata
        metadata = processor.extract_metadata(temp_path)
        assert 'filename' in metadata
        
    finally:
        Path(temp_path).unlink(missing_ok=True)
