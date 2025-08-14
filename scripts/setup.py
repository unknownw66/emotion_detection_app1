"""Setup script for emotion detection application"""

import subprocess
import sys
import os
from pathlib import Path


def run_command(command, description):
    """Run a system command with error handling
    
    Args:
        command: Command to execute
        description: Description of what the command does
    """
    print(f"\n{description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✓ {description} completed successfully")
        if result.stdout:
            print(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} failed")
        print(f"Error: {e.stderr}")
        return False
    return True


def check_python_version():
    """Check if Python version is compatible"""
    print("Checking Python version...")
    version = sys.version_info
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"✗ Python 3.8+ required, found {version.major}.{version.minor}")
        return False
    
    print(f"✓ Python {version.major}.{version.minor}.{version.micro} is compatible")
    return True


def setup_virtual_environment():
    """Setup virtual environment"""
    venv_path = Path("venv")
    
    if venv_path.exists():
        print("✓ Virtual environment already exists")
        return True
    
    if not run_command(f"{sys.executable} -m venv venv", "Creating virtual environment"):
        return False
    
    return True


def get_activation_command():
    """Get the appropriate activation command for the current OS"""
    if os.name == 'nt':  # Windows
        return "venv\\Scripts\\activate"
    else:  # Unix/Linux/macOS
        return "source venv/bin/activate"


def install_dependencies():
    """Install required dependencies"""
    # Determine pip and python executables
    if os.name == 'nt':  # Windows
        pip_executable = "venv\\Scripts\\pip"
        python_executable = "venv\\Scripts\\python"
    else:  # Unix/Linux/macOS
        pip_executable = "venv/bin/pip"
        python_executable = "venv/bin/python"
    
    commands = [
        (f"{python_executable} -m pip install --upgrade pip", "Upgrading pip"),
        (f"{pip_executable} install -r requirements.txt", "Installing dependencies"),
    ]
    
    for command, description in commands:
        if not run_command(command, description):
            return False
    
    return True



def verify_installation():
    """Verify that key dependencies are installed"""
    print("\nVerifying installation...")
    
    # Determine python executable
    if os.name == 'nt':  # Windows
        python_executable = "venv\\Scripts\\python"
    else:  # Unix/Linux/macOS
        python_executable = "venv/bin/python"
    
    test_imports = [
        "import cv2; print(f'OpenCV: {cv2.__version__}')",
        "import numpy; print(f'NumPy: {numpy.__version__}')",
        "import PIL; print(f'Pillow: {PIL.__version__}')",
        "import yaml; print('PyYAML: OK')",
        "import pytest; print(f'Pytest: {pytest.__version__}')",
        "try:\n    import deepface\n    print('DeepFace: OK')\nexcept ImportError:\n    print('DeepFace: Not available (will use mock analysis)')"
    ]
    
    for test_import in test_imports:
        try:
            result = subprocess.run(
                [python_executable, "-c", test_import],
                capture_output=True,
                text=True,
                check=False
            )
            
            if result.returncode == 0:
                print(f"✓ {result.stdout.strip()}")
            else:
                print(f"⚠ Import test failed: {result.stderr.strip()}")
                
        except Exception as e:
            print(f"✗ Error testing imports: {e}")
    
    return True


def create_config_file():
    """Create default configuration file if it doesn't exist"""
    config_file = Path("config.yaml")
    
    if config_file.exists():
        print("✓ Configuration file already exists")
        return True
    
    print("Creating default configuration file...")
    
    default_config = '''# Emotion Detection App Configuration
app:
  name: "Emotion Detection App"
  version: "1.0.0"
  debug: false

detection:
  face_cascade_path: "haarcascade_frontalface_default.xml"
  scale_factor: 1.1
  min_neighbors: 5
  min_size: [30, 30]
  max_faces: 10

emotion:
  model: "Emotion"
  backend: "opencv"
  confidence_threshold: 0.5
  emotions: ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

camera:
  device_id: 0
  fps: 30
  width: 640
  height: 480

processing:
  batch_size: 10
  max_workers: 4
  cache_results: true
  output_formats: ["json", "csv"]

gui:
  window_size: [1200, 800]
  theme: "default"
  auto_save_results: true

logging:
  level: "INFO"
  file: "emotion_detection.log"
  max_size: 10485760  # 10MB
  backup_count: 5
'''
    
    try:
        with open(config_file, 'w') as f:
            f.write(default_config)
        print("✓ Default configuration file created")
        return True
    except Exception as e:
        print(f"✗ Error creating configuration file: {e}")
        return False


def create_directories():
    """Create necessary directories"""
    directories = ["models", "logs", "output", "temp"]
    
    for directory in directories:
        dir_path = Path(directory)
        dir_path.mkdir(exist_ok=True)
        print(f"✓ Directory '{directory}' ready")
    
    return True


def main():
    """Main setup function"""
    print("=== Emotion Detection App Setup ===")
    print("This script will set up the environment for the Emotion Detection App.")
    print()
    
    steps = [
        ("Checking Python version", check_python_version),
        ("Setting up virtual environment", setup_virtual_environment),
        ("Installing dependencies", install_dependencies),
        ("Verifying installation", verify_installation),
        ("Creating configuration file", create_config_file),
        ("Creating directories", create_directories),
    ]
    
    for step_name, step_function in steps:
        if not step_function():
            print(f"\n✗ Setup failed at: {step_name}")
            print("Please resolve the issue and run setup again.")
            sys.exit(1)
    
    print("\n" + "="*50)
    print("✓ Setup completed successfully!")
    print("\nNext steps:")
    print(f"1. Activate virtual environment: {get_activation_command()}")
    print("2. Run the application: python scripts/run_app.py")
    print("3. Or run tests: python -m pytest tests/")
    print("\nFor detailed usage instructions, see docs/usage.md")


if __name__ == "__main__":
    main()
