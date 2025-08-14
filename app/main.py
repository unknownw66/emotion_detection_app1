"""Main application entry point"""

import sys
import os
import logging
from pathlib import Path
from typing import Optional

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.utils.config import ConfigManager
from app.utils.logger import setup_logging
from app.gui.main_window import MainWindow


class EmotionDetectionApp:
    """Main emotion detection application class"""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize application
        
        Args:
            config_path: Optional path to configuration file
        """
        self.config_manager = ConfigManager(config_path)
        self.main_window = None
        self.setup_logging()
        
        # Validate configuration
        if not self.config_manager.validate_config():
            logging.error("Configuration validation failed")
            sys.exit(1)
    
    def setup_logging(self) -> None:
        """Setup application logging"""
        try:
            logging_config = self.config_manager.get_section('logging')
            setup_logging(logging_config)
            logging.info("Application starting...")
            
        except Exception as e:
            print(f"Error setting up logging: {e}")
            sys.exit(1)
    
    def run(self) -> None:
        """Run the application"""
        try:
            # Create and run main window
            self.main_window = MainWindow(self.config_manager)
            self.main_window.run()
            
        except KeyboardInterrupt:
            logging.info("Application interrupted by user")
            
        except Exception as e:
            logging.error(f"Application error: {e}", exc_info=True)
            raise
            
        finally:
            self.cleanup()
    
    def cleanup(self) -> None:
        """Cleanup application resources"""
        try:
            logging.info("Application shutting down...")
            
            # Save configuration if needed
            if self.config_manager:
                self.config_manager.save_config()
            
        except Exception as e:
            logging.error(f"Error during cleanup: {e}")


def main():
    """Main entry point function"""
    try:
        # Handle command line arguments
        config_path = None
        if len(sys.argv) > 1:
            config_path = sys.argv[1]
        
        # Create and run application
        app = EmotionDetectionApp(config_path)
        app.run()
        
    except Exception as e:
        print(f"Failed to start application: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
