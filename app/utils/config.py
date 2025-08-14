"""Configuration management utilities"""

import yaml
import os
from pathlib import Path
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class ConfigManager:
    """Manage application configuration"""
    
    DEFAULT_CONFIG = {
        'app': {
            'name': 'Emotion Detection App',
            'version': '1.0.0',
            'debug': False
        },
        'detection': {
            'face_cascade_path': 'haarcascade_frontalface_default.xml',
            'scale_factor': 1.1,
            'min_neighbors': 5,
            'min_size': [30, 30],
            'max_faces': 10
        },
        'emotion': {
            'model': 'Emotion',
            'backend': 'opencv',
            'confidence_threshold': 0.5,
            'emotions': ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
        },
        'camera': {
            'device_id': 0,
            'fps': 30,
            'width': 640,
            'height': 480
        },
        'processing': {
            'batch_size': 10,
            'max_workers': 4,
            'cache_results': True,
            'output_formats': ['json', 'csv']
        },
        'gui': {
            'window_size': [1200, 800],
            'theme': 'default',
            'auto_save_results': True
        },
        'logging': {
            'level': 'INFO',
            'file': 'emotion_detection.log',
            'max_size': 10485760,
            'backup_count': 5
        }
    }
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize configuration manager
        
        Args:
            config_path: Path to configuration file
        """
        self.config_path = Path(config_path) if config_path else Path('config.yaml')
        self.config = self.DEFAULT_CONFIG.copy()
        self.load_config()
    
    def load_config(self) -> None:
        """Load configuration from file"""
        try:
            if self.config_path.exists():
                with open(self.config_path, 'r', encoding='utf-8') as file:
                    user_config = yaml.safe_load(file)
                    if user_config:
                        self._merge_config(self.config, user_config)
                        logger.info(f"Configuration loaded from {self.config_path}")
            else:
                logger.info("Configuration file not found, using defaults")
                self.save_config()  # Create default config file
                
        except Exception as e:
            logger.error(f"Error loading configuration: {e}")
            logger.info("Using default configuration")
    
    def save_config(self) -> None:
        """Save current configuration to file"""
        try:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(self.config_path, 'w', encoding='utf-8') as file:
                yaml.dump(self.config, file, default_flow_style=False, indent=2)
            
            logger.info(f"Configuration saved to {self.config_path}")
            
        except Exception as e:
            logger.error(f"Error saving configuration: {e}")
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value by key
        
        Args:
            key: Configuration key (dot-separated for nested values)
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any) -> None:
        """Set configuration value by key
        
        Args:
            key: Configuration key (dot-separated for nested values)
            value: Value to set
        """
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def _merge_config(self, base: Dict[str, Any], update: Dict[str, Any]) -> None:
        """Recursively merge configuration dictionaries
        
        Args:
            base: Base configuration dictionary
            update: Update configuration dictionary
        """
        for key, value in update.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._merge_config(base[key], value)
            else:
                base[key] = value
    
    def validate_config(self) -> bool:
        """Validate configuration values
        
        Returns:
            True if configuration is valid, False otherwise
        """
        try:
            # Validate required sections
            required_sections = ['app', 'detection', 'emotion', 'camera', 'gui', 'logging']
            for section in required_sections:
                if section not in self.config:
                    logger.error(f"Missing required configuration section: {section}")
                    return False
            
            # Validate specific values
            if not isinstance(self.get('detection.min_size'), list) or len(self.get('detection.min_size')) != 2:
                logger.error("Invalid detection.min_size configuration")
                return False
            
            if not isinstance(self.get('gui.window_size'), list) or len(self.get('gui.window_size')) != 2:
                logger.error("Invalid gui.window_size configuration")
                return False
            
            logger.info("Configuration validation successful")
            return True
            
        except Exception as e:
            logger.error(f"Configuration validation error: {e}")
            return False
    
    def get_section(self, section: str) -> Dict[str, Any]:
        """Get entire configuration section
        
        Args:
            section: Section name
            
        Returns:
            Configuration section as dictionary
        """
        return self.config.get(section, {})
    
    def reload(self) -> None:
        """Reload configuration from file"""
        self.config = self.DEFAULT_CONFIG.copy()
        self.load_config()
