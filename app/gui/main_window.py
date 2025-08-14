"""Main GUI window implementation"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import threading
import time
from pathlib import Path
from typing import Dict, Any, Optional, List, Callable
import logging

from ..core import FaceDetector, EmotionAnalyzer, ImageProcessor
from ..utils import ConfigManager, get_logger
from .widgets import VideoPanel, ResultsPanel, ProgressPanel, SettingsPanel
from .dialogs import AboutDialog, SettingsDialog, ErrorDialog

logger = get_logger(__name__)


class MainWindow:
    """Main application window"""
    
    def __init__(self, config_manager: ConfigManager):
        """Initialize main window
        
        Args:
            config_manager: Configuration manager instance
        """
        self.config = config_manager
        self.root = tk.Tk()
        self.setup_window()
        
        # Core components
        self.face_detector = FaceDetector(self.config.get_section('detection'))
        self.emotion_analyzer = EmotionAnalyzer(self.config.get_section('emotion'))
        self.image_processor = ImageProcessor(self.config.get_section('processing'))
        
        # GUI state
        self.camera = None
        self.camera_running = False
        self.current_image = None
        self.processing_thread = None
        self.batch_cancelled = False
        
        # Create GUI components
        self.create_menu()
        self.create_toolbar()
        self.create_main_content()
        self.create_status_bar()
        
        # Bind events
        self.bind_events()
        
        logger.info("Main window initialized")
    
    def setup_window(self) -> None:
        """Setup main window properties"""
        window_size = self.config.get('gui.window_size', [1200, 800])
        
        self.root.title(self.config.get('app.name', 'Emotion Detection App'))
        self.root.geometry(f"{window_size[0]}x{window_size[1]}")
        self.root.minsize(800, 600)
        
        # Configure grid weights
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)
        
        # Set icon if available
        try:
            # You can add an icon file here
            pass
        except Exception:
            pass
    
    def create_menu(self) -> None:
        """Create application menu bar"""
        self.menubar = tk.Menu(self.root)
        self.root.config(menu=self.menubar)
        
        # File menu
        file_menu = tk.Menu(self.menubar, tearoff=0)
        self.menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Open Image", command=self.open_image, accelerator="Ctrl+O")
        file_menu.add_command(label="Open Folder", command=self.open_folder, accelerator="Ctrl+Shift+O")
        file_menu.add_separator()
        file_menu.add_command(label="Save Results", command=self.save_results, accelerator="Ctrl+S")
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.quit_app, accelerator="Ctrl+Q")
        
        # View menu
        view_menu = tk.Menu(self.menubar, tearoff=0)
        self.menubar.add_cascade(label="View", menu=view_menu)
        view_menu.add_command(label="Show Camera", command=self.toggle_camera)
        view_menu.add_command(label="Clear Results", command=self.clear_results)
        
        # Tools menu
        tools_menu = tk.Menu(self.menubar, tearoff=0)
        self.menubar.add_cascade(label="Tools", menu=tools_menu)
        tools_menu.add_command(label="Settings", command=self.show_settings)
        tools_menu.add_command(label="Batch Process", command=self.batch_process)
        
        # Help menu
        help_menu = tk.Menu(self.menubar, tearoff=0)
        self.menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="About", command=self.show_about)
    
    def create_toolbar(self) -> None:
        """Create toolbar with common actions"""
        self.toolbar = ttk.Frame(self.root)
        self.toolbar.grid(row=0, column=0, sticky="ew", padx=5, pady=2)
        
        # Buttons
        ttk.Button(self.toolbar, text="Open Image", command=self.open_image).pack(side=tk.LEFT, padx=2)
        ttk.Button(self.toolbar, text="Open Folder", command=self.open_folder).pack(side=tk.LEFT, padx=2)
        
        ttk.Separator(self.toolbar, orient=tk.VERTICAL).pack(side=tk.LEFT, padx=5, fill=tk.Y)
        
        self.camera_btn = ttk.Button(self.toolbar, text="Start Camera", command=self.toggle_camera)
        self.camera_btn.pack(side=tk.LEFT, padx=2)
        
        ttk.Separator(self.toolbar, orient=tk.VERTICAL).pack(side=tk.LEFT, padx=5, fill=tk.Y)
        
        ttk.Button(self.toolbar, text="Batch Process", command=self.batch_process).pack(side=tk.LEFT, padx=2)
        ttk.Button(self.toolbar, text="Settings", command=self.show_settings).pack(side=tk.LEFT, padx=2)
    
    def create_main_content(self) -> None:
        """Create main content area"""
        # Main container
        self.main_frame = ttk.Frame(self.root)
        self.main_frame.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)
        self.main_frame.grid_rowconfigure(0, weight=1)
        self.main_frame.grid_columnconfigure(0, weight=2)
        self.main_frame.grid_columnconfigure(1, weight=1)
        
        # Create notebook for tabbed interface
        self.notebook = ttk.Notebook(self.main_frame)
        self.notebook.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        
        # Image/Video tab
        self.video_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.video_frame, text="Image/Video")
        self.video_panel = VideoPanel(self.video_frame)
        
        # Results tab
        self.results_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.results_frame, text="Results")
        self.results_panel = ResultsPanel(self.results_frame)
        
        # Progress tab
        self.progress_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.progress_frame, text="Progress")
        self.progress_panel = ProgressPanel(self.progress_frame)
        
        # Settings panel (right side)
        self.settings_panel = SettingsPanel(self.main_frame, self.config)
        self.settings_panel.grid(row=0, column=1, sticky="nsew")
    
    def create_status_bar(self) -> None:
        """Create status bar"""
        self.status_bar = ttk.Frame(self.root)
        self.status_bar.grid(row=2, column=0, sticky="ew", padx=5, pady=2)
        
        self.status_label = ttk.Label(self.status_bar, text="Ready")
        self.status_label.pack(side=tk.LEFT)
        
        # Progress bar
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(self.status_bar, variable=self.progress_var, length=200)
        self.progress_bar.pack(side=tk.RIGHT, padx=(0, 10))
    
    def bind_events(self) -> None:
        """Bind keyboard events and other events"""
        self.root.bind('<Control-o>', lambda e: self.open_image())
        self.root.bind('<Control-O>', lambda e: self.open_folder())
        self.root.bind('<Control-s>', lambda e: self.save_results())
        self.root.bind('<Control-q>', lambda e: self.quit_app())
        
        self.root.protocol("WM_DELETE_WINDOW", self.quit_app)
    
    def open_image(self) -> None:
        """Open single image file"""
        file_types = [
            ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif *.webp"),
            ("All files", "*.*")
        ]
        
        filename = filedialog.askopenfilename(
            title="Select Image",
            filetypes=file_types
        )
        
        if filename:
            self.process_single_image(filename)
    
    def open_folder(self) -> None:
        """Open folder for batch processing"""
        folder_path = filedialog.askdirectory(title="Select Folder")
        
        if folder_path:
            self.batch_process_folder(folder_path)
    
    def process_single_image(self, image_path: str) -> None:
        """Process a single image
        
        Args:
            image_path: Path to image file
        """
        try:
            self.update_status("Loading image...")
            
            # Load image
            image = self.image_processor.load_image(image_path)
            if image is None:
                self.show_error("Failed to load image", f"Could not load image: {image_path}")
                return
            
            self.current_image = image
            self.update_status("Processing...")
            
            # Detect faces
            faces = self.face_detector.detect_faces(image)
            self.update_status(f"Found {len(faces)} faces")
            
            # Analyze emotions
            if faces:
                emotion_results = self.emotion_analyzer.analyze_multiple_faces(image, faces)
                
                # Update displays
                self.video_panel.display_image(image, faces, emotion_results)
                self.results_panel.update_results(emotion_results)
                
                self.update_status(f"Processed {len(faces)} faces successfully")
            else:
                self.video_panel.display_image(image)
                self.results_panel.clear_results()
                self.update_status("No faces detected")
                
        except Exception as e:
            logger.error(f"Error processing image: {e}")
            self.show_error("Processing Error", f"Error processing image: {e}")
            self.update_status("Error")
    
    def toggle_camera(self) -> None:
        """Toggle camera on/off"""
        if not self.camera_running:
            self.start_camera()
        else:
            self.stop_camera()
    
    def start_camera(self) -> None:
        """Start camera feed"""
        try:
            camera_config = self.config.get_section('camera')
            device_id = camera_config.get('device_id', 0)
            
            self.camera = cv2.VideoCapture(device_id)
            
            if not self.camera.isOpened():
                self.show_error("Camera Error", "Could not open camera")
                return
            
            # Set camera properties
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, camera_config.get('width', 640))
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_config.get('height', 480))
            self.camera.set(cv2.CAP_PROP_FPS, camera_config.get('fps', 30))
            
            self.camera_running = True
            self.camera_btn.config(text="Stop Camera")
            
            # Start camera thread
            self.camera_thread = threading.Thread(target=self.camera_loop, daemon=True)
            self.camera_thread.start()
            
            self.update_status("Camera started")
            
        except Exception as e:
            logger.error(f"Error starting camera: {e}")
            self.show_error("Camera Error", f"Error starting camera: {e}")
    
    def stop_camera(self) -> None:
        """Stop camera feed"""
        try:
            self.camera_running = False
            
            if self.camera:
                self.camera.release()
                self.camera = None
            
            self.camera_btn.config(text="Start Camera")
            self.update_status("Camera stopped")
            
        except Exception as e:
            logger.error(f"Error stopping camera: {e}")
    
    def camera_loop(self) -> None:
        """Camera processing loop"""
        fps = self.config.get('camera.fps', 30)
        frame_delay = 1.0 / fps
        
        while self.camera_running and self.camera:
            try:
                ret, frame = self.camera.read()
                if not ret:
                    break
                
                # Process frame
                faces = self.face_detector.detect_faces(frame)
                
                if faces:
                    emotion_results = self.emotion_analyzer.analyze_multiple_faces(frame, faces)
                    self.video_panel.display_image(frame, faces, emotion_results)
                    
                    # Update results panel periodically
                    if time.time() % 1 < frame_delay:  # Update once per second
                        self.results_panel.update_results(emotion_results)
                else:
                    self.video_panel.display_image(frame)
                
                time.sleep(frame_delay)
                
            except Exception as e:
                logger.error(f"Camera loop error: {e}")
                break
        
        self.camera_running = False
    
    def batch_process(self) -> None:
        """Show batch processing dialog"""
        folder_path = filedialog.askdirectory(title="Select Folder for Batch Processing")
        
        if folder_path:
            self.batch_process_folder(folder_path)
    
    def batch_process_folder(self, folder_path: str) -> None:
        """Process all images in a folder
        
        Args:
            folder_path: Path to folder containing images
        """
        try:
            folder = Path(folder_path)
            
            # Find all image files
            image_files = []
            for ext in self.image_processor.get_supported_formats():
                image_files.extend(folder.glob(f"*{ext}"))
                image_files.extend(folder.glob(f"*{ext.upper()}"))
            
            if not image_files:
                self.show_error("No Images", "No supported image files found in the selected folder")
                return
            
            # Switch to progress tab
            self.notebook.select(2)  # Progress tab
            
            # Start batch processing in separate thread
            self.batch_cancelled = False
            self.processing_thread = threading.Thread(
                target=self._batch_process_worker,
                args=(image_files,),
                daemon=True
            )
            self.processing_thread.start()
            
        except Exception as e:
            logger.error(f"Batch processing error: {e}")
            self.show_error("Batch Processing Error", f"Error: {e}")
    
    def _batch_process_worker(self, image_files: List[Path]) -> None:
        """Worker function for batch processing
        
        Args:
            image_files: List of image file paths
        """
        try:
            total_files = len(image_files)
            results = []
            
            self.progress_panel.start_batch(total_files)
            
            for i, image_file in enumerate(image_files):
                if self.batch_cancelled:
                    break
                
                try:
                    # Update progress
                    progress = (i + 1) / total_files
                    self.root.after(0, self.update_progress, progress, f"Processing {image_file.name}")
                    
                    # Process image
                    image = self.image_processor.load_image(image_file)
                    if image is None:
                        continue
                    
                    faces = self.face_detector.detect_faces(image)
                    emotion_results = self.emotion_analyzer.analyze_multiple_faces(image, faces)
                    
                    # Store results
                    file_result = {
                        'filename': image_file.name,
                        'filepath': str(image_file),
                        'faces_detected': len(faces),
                        'emotions': emotion_results
                    }
                    results.append(file_result)
                    
                    # Update progress panel
                    self.root.after(0, self.progress_panel.add_result, file_result)
                    
                except Exception as e:
                    logger.error(f"Error processing {image_file}: {e}")
                    continue
            
            # Save results if auto-save is enabled
            if self.config.get('gui.auto_save_results', True) and results:
                output_file = Path(image_files[0].parent) / f"emotion_results_{int(time.time())}.json"
                self._save_batch_results(results, output_file)
            
            self.root.after(0, self.progress_panel.complete_batch, results)
            self.root.after(0, self.update_status, f"Batch processing complete: {len(results)} files processed")
            
        except Exception as e:
            logger.error(f"Batch processing worker error: {e}")
            self.root.after(0, self.show_error, "Batch Processing Error", f"Error: {e}")
    
    def cancel_batch_processing(self) -> None:
        """Cancel ongoing batch processing"""
        self.batch_cancelled = True
        self.update_status("Batch processing cancelled")
    
    def save_results(self) -> None:
        """Save current results"""
        if not hasattr(self, 'current_results') or not self.current_results:
            self.show_error("No Results", "No results to save")
            return
        
        file_types = [
            ("JSON files", "*.json"),
            ("CSV files", "*.csv"),
            ("All files", "*.*")
        ]
        
        filename = filedialog.asksaveasfilename(
            title="Save Results",
            filetypes=file_types,
            defaultextension=".json"
        )
        
        if filename:
            self._save_batch_results(self.current_results, filename)
    
    def _save_batch_results(self, results: List[Dict[str, Any]], filename: str) -> None:
        """Save batch results to file
        
        Args:
            results: Results to save
            filename: Output filename
        """
        try:
            from ..utils.helpers import save_results_to_json, save_results_to_csv
            
            file_path = Path(filename)
            
            if file_path.suffix.lower() == '.csv':
                # Flatten results for CSV
                flattened_results = []
                for result in results:
                    for i, emotion_data in enumerate(result.get('emotions', [])):
                        flat_result = {
                            'filename': result['filename'],
                            'face_id': i,
                            'dominant_emotion': emotion_data.get('dominant_emotion'),
                            'confidence': emotion_data.get('confidence'),
                            **emotion_data.get('emotions', {})
                        }
                        flattened_results.append(flat_result)
                
                success = save_results_to_csv(flattened_results, filename)
            else:
                success = save_results_to_json(results, filename)
            
            if success:
                self.update_status(f"Results saved: {filename}")
            else:
                self.show_error("Save Error", "Failed to save results")
                
        except Exception as e:
            logger.error(f"Error saving results: {e}")
            self.show_error("Save Error", f"Error saving results: {e}")
    
    def clear_results(self) -> None:
        """Clear all results"""
        self.results_panel.clear_results()
        self.progress_panel.clear_results()
        self.video_panel.clear_display()
        self.current_results = []
        self.update_status("Results cleared")
    
    def show_settings(self) -> None:
        """Show settings dialog"""
        dialog = SettingsDialog(self.root, self.config)
        self.root.wait_window(dialog.dialog)
    
    def show_about(self) -> None:
        """Show about dialog"""
        dialog = AboutDialog(self.root, self.config)
        self.root.wait_window(dialog.dialog)
    
    def show_error(self, title: str, message: str) -> None:
        """Show error dialog
        
        Args:
            title: Error dialog title
            message: Error message
        """
        ErrorDialog(self.root, title, message)
    
    def update_status(self, message: str) -> None:
        """Update status bar message
        
        Args:
            message: Status message
        """
        self.status_label.config(text=message)
        self.root.update_idletasks()
    
    def update_progress(self, progress: float, message: str = "") -> None:
        """Update progress bar
        
        Args:
            progress: Progress value (0.0 to 1.0)
            message: Optional status message
        """
        self.progress_var.set(progress * 100)
        if message:
            self.update_status(message)
        self.root.update_idletasks()
    
    def quit_app(self) -> None:
        """Quit application"""
        try:
            # Stop camera if running
            if self.camera_running:
                self.stop_camera()
            
            # Cancel any ongoing processing
            self.batch_cancelled = True
            
            # Save configuration
            self.config.save_config()
            
            # Destroy window
            self.root.quit()
            self.root.destroy()
            
        except Exception as e:
            logger.error(f"Error during application quit: {e}")
    
    def run(self) -> None:
        """Start the application"""
        try:
            logger.info("Starting application")
            self.update_status("Application started")
            self.root.mainloop()
        except Exception as e:
            logger.error(f"Error running application: {e}")
            raise
