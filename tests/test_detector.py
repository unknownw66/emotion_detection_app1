"""Tests for face detector module"""

import pytest
import numpy as np
import cv2
from unittest.mock import Mock, patch

from app.core.detector import FaceDetector


class TestFaceDetector:
    """Test cases for FaceDetector class"""
    
    @pytest.fixture
    def detector_config(self):
        """Detector configuration for testing"""
        return {
            'scale_factor': 1.1,
            'min_neighbors': 5,
            'min_size': [30, 30],
            'max_faces': 10
        }
    
    @pytest.fixture
    def face_detector(self, detector_config):
        """Face detector instance for testing"""
        return FaceDetector(detector_config)
    
    @pytest.fixture
    def test_image(self):
        """Create test image"""
        # Create a simple test image (gray rectangle)
        image = np.ones((200, 200, 3), dtype=np.uint8) * 128
        return image
    
    def test_detector_initialization(self, detector_config):
        """Test detector initialization"""
        detector = FaceDetector(detector_config)
        
        assert detector.config == detector_config
        assert detector.face_cascade is not None
    
    def test_detect_faces_empty_image(self, face_detector):
        """Test face detection with empty image"""
        empty_image = np.array([])
        faces = face_detector.detect_faces(empty_image)
        
        assert faces == []
    
    def test_detect_faces_none_image(self, face_detector):
        """Test face detection with None image"""
        faces = face_detector.detect_faces(None)
        
        assert faces == []
    
    def test_detect_faces_valid_image(self, face_detector, test_image):
        """Test face detection with valid image"""
        # Mock the cascade detection to return test faces
        with patch.object(face_detector.face_cascade, 'detectMultiScale') as mock_detect:
            mock_detect.return_value = np.array([[50, 50, 100, 100], [150, 50, 80, 80]])
            
            faces = face_detector.detect_faces(test_image)
            
            assert len(faces) == 2
            assert faces[0] == (50, 50, 100, 100)
            assert faces[1] == (150, 50, 80, 80)
    
    def test_validate_faces(self, face_detector):
        """Test face validation"""
        faces = [(10, 10, 50, 50), (-5, 10, 30, 30), (100, 100, 200, 200)]
        image_shape = (150, 150)
        
        validated_faces = face_detector.validate_faces(faces, image_shape)
        
        # Should filter out invalid faces and clamp coordinates
        assert len(validated_faces) <= len(faces)
        
        for face in validated_faces:
            x, y, w, h = face
            assert x >= 0 and y >= 0
            assert w > 0 and h > 0
    
    def test_draw_faces(self, face_detector, test_image):
        """Test drawing faces on image"""
        faces = [(50, 50, 100, 100)]
        
        result_image = face_detector.draw_faces(test_image, faces)
        
        assert result_image.shape == test_image.shape
        assert not np.array_equal(result_image, test_image)  # Image should be modified
    
    def test_max_faces_limit(self, face_detector, test_image):
        """Test maximum faces limit"""
        # Mock detection to return more faces than limit
        with patch.object(face_detector.face_cascade, 'detectMultiScale') as mock_detect:
            # Return 15 faces (more than max_faces=10)
            mock_faces = np.array([[i*10, i*10, 50, 50] for i in range(15)])
            mock_detect.return_value = mock_faces
            
            faces = face_detector.detect_faces(test_image)
            
            # Should be limited to max_faces
            assert len(faces) <= face_detector.config['max_faces']


@pytest.fixture
def sample_image():
    """Create sample image for testing"""
    return np.ones((200, 200, 3), dtype=np.uint8) * 128


def test_face_detector_integration(sample_image):
    """Integration test for face detector"""
    config = {
        'scale_factor': 1.1,
        'min_neighbors': 5,
        'min_size': [30, 30],
        'max_faces': 10
    }
    
    detector = FaceDetector(config)
    faces = detector.detect_faces(sample_image)
    
    # Should return list (might be empty for this simple test image)
    assert isinstance(faces, list)
    
    # All faces should be valid tuples
    for face in faces:
        assert isinstance(face, tuple)
        assert len(face) == 4
        x, y, w, h = face
        assert all(isinstance(coord, (int, np.integer)) for coord in face)
        assert w > 0 and h > 0
