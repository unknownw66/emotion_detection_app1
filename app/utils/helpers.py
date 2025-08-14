"""Helper utility functions"""

import time
import functools
from typing import Any, Callable, Dict, List, Optional, Union
from pathlib import Path
import hashlib
import json
import csv
import threading


def timing_decorator(func: Callable) -> Callable:
    """Decorator to measure function execution time
    
    Args:
        func: Function to measure
        
    Returns:
        Decorated function
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(f"{func.__name__} took {end_time - start_time:.4f} seconds")
        return result
    return wrapper


def safe_execute(func: Callable, default_return: Any = None, 
                log_errors: bool = True) -> Callable:
    """Decorator for safe function execution with error handling
    
    Args:
        func: Function to execute safely
        default_return: Default return value on error
        log_errors: Whether to log errors
        
    Returns:
        Decorated function
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            if log_errors:
                import logging
                logging.error(f"Error in {func.__name__}: {e}")
            return default_return
    return wrapper


def get_file_hash(file_path: Union[str, Path], algorithm: str = 'md5') -> str:
    """Calculate hash of a file
    
    Args:
        file_path: Path to file
        algorithm: Hashing algorithm ('md5', 'sha1', 'sha256')
        
    Returns:
        File hash as hex string
    """
    hash_algo = hashlib.new(algorithm)
    
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_algo.update(chunk)
    
    return hash_algo.hexdigest()


def ensure_directory(path: Union[str, Path]) -> Path:
    """Ensure directory exists, create if necessary
    
    Args:
        path: Directory path
        
    Returns:
        Path object
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_results_to_json(results: Dict[str, Any], output_path: Union[str, Path]) -> bool:
    """Save results to JSON file
    
    Args:
        results: Results dictionary
        output_path: Output file path
        
    Returns:
        True if saved successfully
    """
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
        return True
    except Exception as e:
        import logging
        logging.error(f"Error saving JSON results: {e}")
        return False


def save_results_to_csv(results: List[Dict[str, Any]], output_path: Union[str, Path]) -> bool:
    """Save results to CSV file
    
    Args:
        results: List of result dictionaries
        output_path: Output file path
        
    Returns:
        True if saved successfully
    """
    try:
        if not results:
            return False
        
        fieldnames = results[0].keys()
        
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        
        return True
    except Exception as e:
        import logging
        logging.error(f"Error saving CSV results: {e}")
        return False


def format_emotion_results(emotion_data: Dict[str, Any]) -> str:
    """Format emotion analysis results for display
    
    Args:
        emotion_data: Emotion analysis results
        
    Returns:
        Formatted string
    """
    if not emotion_data or emotion_data.get('status') != 'success':
        return "No emotion detected"
    
    dominant = emotion_data.get('dominant_emotion', 'unknown')
    confidence = emotion_data.get('confidence', 0.0)
    
    emotions = emotion_data.get('emotions', {})
    emotion_list = []
    
    for emotion, score in sorted(emotions.items(), key=lambda x: x[1], reverse=True):
        emotion_list.append(f"{emotion}: {score:.1%}")
    
    result = f"Dominant: {dominant.title()} ({confidence:.1%})"
    if emotion_list:
        result += f"\nAll emotions: {', '.join(emotion_list[:3])}"
    
    return result


class ThreadSafeCounter:
    """Thread-safe counter for progress tracking"""
    
    def __init__(self, initial_value: int = 0):
        """Initialize counter
        
        Args:
            initial_value: Initial counter value
        """
        self._value = initial_value
        self._lock = threading.Lock()
    
    def increment(self, amount: int = 1) -> int:
        """Increment counter
        
        Args:
            amount: Amount to increment
            
        Returns:
            New counter value
        """
        with self._lock:
            self._value += amount
            return self._value
    
    def decrement(self, amount: int = 1) -> int:
        """Decrement counter
        
        Args:
            amount: Amount to decrement
            
        Returns:
            New counter value
        """
        with self._lock:
            self._value -= amount
            return self._value
    
    @property
    def value(self) -> int:
        """Get current counter value"""
        with self._lock:
            return self._value
    
    def reset(self, value: int = 0) -> None:
        """Reset counter to specified value
        
        Args:
            value: Reset value
        """
        with self._lock:
            self._value = value


class ProgressTracker:
    """Progress tracking utility"""
    
    def __init__(self, total: int, callback: Optional[Callable] = None):
        """Initialize progress tracker
        
        Args:
            total: Total number of items to process
            callback: Optional callback function for progress updates
        """
        self.total = total
        self.current = 0
        self.callback = callback
        self._lock = threading.Lock()
    
    def update(self, increment: int = 1) -> float:
        """Update progress
        
        Args:
            increment: Progress increment
            
        Returns:
            Progress percentage (0.0 to 1.0)
        """
        with self._lock:
            self.current += increment
            progress = min(self.current / self.total, 1.0) if self.total > 0 else 0.0
            
            if self.callback:
                self.callback(progress, self.current, self.total)
            
            return progress
    
    def reset(self) -> None:
        """Reset progress"""
        with self._lock:
            self.current = 0
    
    @property
    def percentage(self) -> float:
        """Get current progress percentage"""
        with self._lock:
            return min(self.current / self.total, 1.0) if self.total > 0 else 0.0
    
    def is_complete(self) -> bool:
        """Check if progress is complete"""
        with self._lock:
            return self.current >= self.total


def validate_image_file(file_path: Union[str, Path]) -> bool:
    """Validate if file is a supported image
    
    Args:
        file_path: Path to file
        
    Returns:
        True if valid image file
    """
    try:
        from .image_processor import ImageProcessor
        
        file_path = Path(file_path)
        
        if not file_path.exists():
            return False
        
        if file_path.suffix.lower() not in ImageProcessor.SUPPORTED_FORMATS:
            return False
        
        # Try to load with PIL to verify it's a valid image
        from PIL import Image
        with Image.open(file_path) as img:
            img.verify()
        
        return True
        
    except Exception:
        return False


def get_system_info() -> Dict[str, Any]:
    """Get system information
    
    Returns:
        Dictionary containing system information
    """
    import platform
    import psutil
    
    try:
        return {
            'platform': platform.platform(),
            'python_version': platform.python_version(),
            'cpu_count': psutil.cpu_count(),
            'memory_total': psutil.virtual_memory().total,
            'memory_available': psutil.virtual_memory().available
        }
    except Exception as e:
        return {'error': str(e)}
