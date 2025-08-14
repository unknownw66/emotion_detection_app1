"""Tests for emotion analyzer module"""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock

from app.core.emotion_analyzer import EmotionAnalyzer


class TestEmotionAnalyzer:
    """Test cases for EmotionAnalyzer class"""
    
    @pytest.fixture
    def analyzer_config(self):
        """Analyzer configuration for testing"""
        return {
            'model': 'Emotion',
            'backend': 'opencv',
            'confidence_threshold': 0.5,
            'emotions': ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
        }
    
    @pytest.fixture
    def emotion_analyzer(self, analyzer_config):
        """Emotion analyzer instance for testing"""
        return EmotionAnalyzer(analyzer_config)
    
    @pytest.fixture
    def test_face_image(self):
        """Create test face image"""
        return np.ones((48, 48, 3), dtype=np.uint8) * 128
    
    def test_analyzer_initialization(self, analyzer_config):
        """Test analyzer initialization"""
        analyzer = EmotionAnalyzer(analyzer_config)
        
        assert analyzer.config == analyzer_config
        assert analyzer.model_name == 'Emotion'
        assert analyzer.backend == 'opencv'
        assert analyzer.confidence_threshold == 0.5
    
    def test_analyze_emotion_none_image(self, emotion_analyzer):
        """Test emotion analysis with None image"""
        result = emotion_analyzer.analyze_emotion(None)
        
        assert result['status'] == 'empty'
        assert result['dominant_emotion'] == 'unknown'
        assert result['confidence'] == 0.0
    
    def test_analyze_emotion_empty_image(self, emotion_analyzer):
        """Test emotion analysis with empty image"""
        empty_image = np.array([])
        result = emotion_analyzer.analyze_emotion(empty_image)
        
        assert result['status'] == 'empty'
        assert result['dominant_emotion'] == 'unknown'
    
    def test_mock_analysis(self, emotion_analyzer, test_face_image):
        """Test mock emotion analysis"""
        # Force mock analysis
        emotion_analyzer._use_mock = True
        
        result = emotion_analyzer.analyze_emotion(test_face_image)
        
        assert result['status'] == 'mock'
        assert 'dominant_emotion' in result
        assert 'emotions' in result
        assert 'confidence' in result
        assert isinstance(result['emotions'], dict)
    
    @patch('app.core.emotion_analyzer.DeepFace')
    def test_deepface_analysis(self, mock_deepface, emotion_analyzer, test_face_image):
        """Test DeepFace emotion analysis"""
        # Mock DeepFace response
        mock_result = {
            'emotion': {
                'angry': 0.1,
                'disgust': 0.05,
                'fear': 0.1,
                'happy': 0.7,
                'sad': 0.02,
                'surprise': 0.01,
                'neutral': 0.02
            },
            'dominant_emotion': 'happy'
        }
        
        mock_deepface.analyze.return_value = mock_result
        emotion_analyzer._use_mock = False
        
        result = emotion_analyzer.analyze_emotion(test_face_image)
        
        assert result['status'] == 'success'
        assert result['dominant_emotion'] == 'happy'
        assert result['confidence'] == 0.7
        assert 'emotions' in result
    
    def test_analyze_multiple_faces(self, emotion_analyzer):
        """Test analyzing multiple faces"""
        image = np.ones((200, 200, 3), dtype=np.uint8) * 128
        faces = [(50, 50, 48, 48), (100, 100, 48, 48)]
        
        results = emotion_analyzer.analyze_multiple_faces(image, faces)
        
        assert len(results) == 2
        
        for i, result in enumerate(results):
            assert result['face_id'] == i
            assert 'dominant_emotion' in result
            assert 'emotions' in result
    
    def test_batch_analyze(self, emotion_analyzer):
        """Test batch emotion analysis"""
        images = [
            np.ones((100, 100, 3), dtype=np.uint8) * 100,
            np.ones((100, 100, 3), dtype=np.uint8) * 150
        ]
        face_regions = [
            [(10, 10, 48, 48)],
            [(20, 20, 48, 48), (50, 50, 48, 48)]
        ]
        
        results = emotion_analyzer.batch_analyze(images, face_regions)
        
        assert len(results) == 2
        assert len(results[0]) == 1  # First image has 1 face
        assert len(results[1]) == 2  # Second image has 2 faces
    
    def test_get_emotion_color(self, emotion_analyzer):
        """Test emotion color mapping"""
        color = emotion_analyzer.get_emotion_color('happy')
        
        assert isinstance(color, tuple)
        assert len(color) == 3
        assert all(0 <= c <= 255 for c in color)
        
        # Test unknown emotion
        unknown_color = emotion_analyzer.get_emotion_color('unknown_emotion')
        assert unknown_color == (255, 255, 255)  # White for unknown
    
    def test_confidence_threshold_filtering(self, emotion_analyzer, test_face_image):
        """Test confidence threshold filtering"""
        # Set high confidence threshold
        emotion_analyzer.confidence_threshold = 0.8
        emotion_analyzer._use_mock = True
        
        result = emotion_analyzer.analyze_emotion(test_face_image)
        
        # Mock analysis should still work, but filtered_emotions might be empty
        assert 'filtered_emotions' in result
        
        # All emotions in filtered_emotions should meet threshold
        for emotion, score in result['filtered_emotions'].items():
            assert score >= emotion_analyzer.confidence_threshold
    
    def test_error_handling(self, emotion_analyzer):
        """Test error handling in emotion analysis"""
        # Test with invalid image data
        invalid_image = "not an image"
        
        with pytest.raises(Exception):
            emotion_analyzer.analyze_emotion(invalid_image)


def test_emotion_analyzer_integration():
    """Integration test for emotion analyzer"""
    config = {
        'model': 'Emotion',
        'backend': 'opencv',
        'confidence_threshold': 0.3,
        'emotions': ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
    }
    
    analyzer = EmotionAnalyzer(config)
    test_image = np.ones((48, 48, 3), dtype=np.uint8) * 128
    
    result = analyzer.analyze_emotion(test_image)
    
    # Should return valid result structure
    assert 'dominant_emotion' in result
    assert 'emotions' in result
    assert 'confidence' in result
    assert 'status' in result
    
    # Status should be either 'success', 'mock', or 'error'
    assert result['status'] in ['success', 'mock', 'error']
