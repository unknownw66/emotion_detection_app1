"""Application launcher script"""

import sys
import os
from pathlib import Path
import subprocess

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def check_virtual_environment():
    """Check if virtual environment is active"""
    return hasattr(sys, 'real_prefix') or (
        hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix
    )


def get_python_executable():
    """Get the appropriate Python executable"""
    if check_virtual_environment():
        return sys.executable
    
    # Try to use virtual environment python if not activated
    if os.name == 'nt':  # Windows
        venv_python = project_root / "venv" / "Scripts" / "python.exe"
    else:  # Unix/Linux/macOS
        venv_python = project_root / "venv" / "bin" / "python"
    
    if venv_python.exists():
        return str(venv_python)
    
    return sys.executable


def check_dependencies():
    """Check if required dependencies are available"""
    try:
        import cv2
        import numpy
        import PIL
        import yaml
        return True
    except ImportError as e:
        print(f"Missing dependency: {e}")
        return False


def run_application():
    """Run the emotion detection application"""
    try:
        # Change to project directory
        os.chdir(project_root)
        
        # Check dependencies
        if not check_dependencies():
            print("\nMissing required dependencies!")
            print("Please run setup first: python scripts/setup.py")
            sys.exit(1)
        
        # Import and run the application
        from app.main import EmotionDetectionApp
        
        print("Starting Emotion Detection Application...")
        print("Loading models and initializing components...")
        
        app = EmotionDetectionApp()
        app.run()
        
    except KeyboardInterrupt:
        print("\nApplication stopped by user.")
        
    except ImportError as e:
        print(f"Import error: {e}")
        print("\nPlease ensure all dependencies are installed:")
        print("1. Run: python scripts/setup.py")
        print("2. Or manually install: pip install -r requirements.txt")
        sys.exit(1)
        
    except Exception as e:
        print(f"Error running application: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def show_help():
    """Show help information"""
    help_text = """
Emotion Detection App Launcher

Usage: python scripts/run_app.py [options]

Options:
  --help, -h     Show this help message
  --version      Show version information
  --config FILE  Use custom configuration file
  --debug        Run in debug mode

Examples:
  python scripts/run_app.py
  python scripts/run_app.py --config custom_config.yaml
  python scripts/run_app.py --debug

For more information, see docs/usage.md
"""
    print(help_text)


def main():
    """Main launcher function"""
    # Handle command line arguments
    args = sys.argv[1:]
    
    if '--help' in args or '-h' in args:
        show_help()
        return
    
    if '--version' in args:
        try:
            from app import __version__
            print(f"Emotion Detection App v{__version__}")
        except ImportError:
            print("Emotion Detection App v1.0.0")
        return
    
    print("=== Emotion Detection App Launcher ===")
    
    # Check if setup has been run
    requirements_file = project_root / "requirements.txt"
    venv_dir = project_root / "venv"
    
    if not requirements_file.exists():
        print("⚠ Requirements file not found!")
        print("Please ensure you're running from the project root directory.")
        sys.exit(1)
    
    if not venv_dir.exists() and not check_virtual_environment():
        print("⚠ Virtual environment not found!")
        print("Please run setup first: python scripts/setup.py")
        response = input("Would you like to run setup now? (y/n): ")
        if response.lower().startswith('y'):
            try:
                subprocess.run([sys.executable, "scripts/setup.py"], check=True)
                print("Setup completed. Starting application...")
            except subprocess.CalledProcessError:
                print("Setup failed. Please run setup manually.")
                sys.exit(1)
        else:
            sys.exit(1)
    
    # Check for debug mode
    if '--debug' in args:
        os.environ['DEBUG'] = '1'
        print("Debug mode enabled")
    
    # Handle custom config file
    config_file = None
    if '--config' in args:
        try:
            config_index = args.index('--config')
            if config_index + 1 < len(args):
                config_file = args[config_index + 1]
                if not Path(config_file).exists():
                    print(f"Config file not found: {config_file}")
                    sys.exit(1)
                print(f"Using config file: {config_file}")
        except (ValueError, IndexError):
            print("Error: --config requires a filename")
            sys.exit(1)
    
    # Set config file in environment if provided
    if config_file:
        os.environ['CONFIG_FILE'] = config_file
    
    # Run the application
    run_application()


if __name__ == "__main__":
    main()
