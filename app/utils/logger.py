"""Logging utilities"""

import logging
import logging.handlers
from pathlib import Path
from typing import Dict, Any, Optional


def setup_logging(config: Dict[str, Any], log_dir: Optional[str] = None) -> None:
    """Setup application logging
    
    Args:
        config: Logging configuration
        log_dir: Directory for log files (optional)
    """
    # Get logging configuration
    log_level = config.get('level', 'INFO').upper()
    log_file = config.get('file', 'emotion_detection.log')
    max_size = config.get('max_size', 10 * 1024 * 1024)  # 10MB
    backup_count = config.get('backup_count', 5)
    
    # Setup log directory
    if log_dir:
        log_path = Path(log_dir) / log_file
        log_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        log_path = Path(log_file)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Setup root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level))
    
    # Clear existing handlers
    root_logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, log_level))
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # File handler with rotation
    try:
        file_handler = logging.handlers.RotatingFileHandler(
            log_path,
            maxBytes=max_size,
            backupCount=backup_count,
            encoding='utf-8'
        )
        file_handler.setLevel(getattr(logging, log_level))
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
        
        logging.info(f"Logging setup complete - Level: {log_level}, File: {log_path}")
        
    except Exception as e:
        logging.warning(f"Could not setup file logging: {e}")


class AppLogger:
    """Application-specific logger wrapper"""
    
    def __init__(self, name: str):
        """Initialize logger for specific component
        
        Args:
            name: Logger name
        """
        self.logger = logging.getLogger(name)
    
    def debug(self, message: str, *args, **kwargs) -> None:
        """Log debug message"""
        self.logger.debug(message, *args, **kwargs)
    
    def info(self, message: str, *args, **kwargs) -> None:
        """Log info message"""
        self.logger.info(message, *args, **kwargs)
    
    def warning(self, message: str, *args, **kwargs) -> None:
        """Log warning message"""
        self.logger.warning(message, *args, **kwargs)
    
    def error(self, message: str, *args, **kwargs) -> None:
        """Log error message"""
        self.logger.error(message, *args, **kwargs)
    
    def critical(self, message: str, *args, **kwargs) -> None:
        """Log critical message"""
        self.logger.critical(message, *args, **kwargs)
    
    def exception(self, message: str, *args, **kwargs) -> None:
        """Log exception with traceback"""
        self.logger.exception(message, *args, **kwargs)


def get_logger(name: str) -> AppLogger:
    """Get application logger for specific component
    
    Args:
        name: Component name
        
    Returns:
        AppLogger instance
    """
    return AppLogger(name)
