"""Custom GUI widgets"""

import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
from PIL import Image, ImageTk
from typing import Dict, Any, List, Optional, Tuple, Callable
import logging

logger = logging.getLogger(__name__)


class VideoPanel:
    """Panel for displaying images and video with emotion overlay"""
    
    def __init__(self, parent: tk.Widget):
        """Initialize video panel
        
        Args:
            parent: Parent widget
        """
        self.parent = parent
        self.current_photo = None
        self.setup_ui()
    
    def setup_ui(self) -> None:
        """Setup user interface"""
        # Main frame
        self.frame = ttk.Frame(self.parent)
        self.frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Image display
        self.image_label = ttk.Label(self.frame, text="No image loaded", anchor=tk.CENTER)
        self.image_label.pack(fill=tk.BOTH, expand=True)
        
        # Control frame
        self.control_frame = ttk.Frame(self.frame)
        self.control_frame.pack(fill=tk.X, pady=(5, 0))
        
        # Zoom controls
        ttk.Label(self.control_frame, text="Zoom:").pack(side=tk.LEFT)
        self.zoom_var = tk.DoubleVar(value=1.0)
        self.zoom_scale = ttk.Scale(
            self.control_frame, 
            from_=0.1, 
            to=3.0, 
            variable=self.zoom_var,
            command=self.on_zoom_change
        )
        self.zoom_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(5, 10))
        
        # Reset button
        ttk.Button(self.control_frame, text="Reset", command=self.reset_zoom).pack(side=tk.RIGHT)
    
    def display_image(self, image: np.ndarray, faces: Optional[List[Tuple[int, int, int, int]]] = None,
                     emotion_results: Optional[List[Dict[str, Any]]] = None) -> None:
        """Display image with optional face detection and emotion analysis overlay
        
        Args:
            image: Image to display
            faces: Optional face bounding boxes
            emotion_results: Optional emotion analysis results
        """
        try:
            display_image = image.copy()
            
            # Draw face rectangles and emotion labels
            if faces and emotion_results:
                for face, emotion_data in zip(faces, emotion_results):
                    x, y, w, h = face
                    
                    # Draw face rectangle
                    cv2.rectangle(display_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    
                    # Get emotion info
                    dominant_emotion = emotion_data.get('dominant_emotion', 'unknown')
                    confidence = emotion_data.get('confidence', 0.0)
                    
                    # Draw emotion label
                    label = f"{dominant_emotion}: {confidence:.1%}"
                    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                    
                    # Label background
                    cv2.rectangle(
                        display_image, 
                        (x, y - label_size[1] - 10), 
                        (x + label_size[0], y), 
                        (0, 255, 0), 
                        -1
                    )
                    
                    # Label text
                    cv2.putText(
                        display_image, 
                        label, 
                        (x, y - 5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        0.6, 
                        (0, 0, 0), 
                        2
                    )
            elif faces:
                # Just draw face rectangles
                for (x, y, w, h) in faces:
                    cv2.rectangle(display_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Convert and display
            self._display_cv_image(display_image)
            
        except Exception as e:
            logger.error(f"Error displaying image: {e}")
    
    def _display_cv_image(self, cv_image: np.ndarray) -> None:
        """Display OpenCV image in Tkinter label
        
        Args:
            cv_image: OpenCV image (BGR format)
        """
        try:
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
            
            # Convert to PIL Image
            pil_image = Image.fromarray(rgb_image)
            
            # Apply zoom
            zoom = self.zoom_var.get()
            if zoom != 1.0:
                new_size = (int(pil_image.width * zoom), int(pil_image.height * zoom))
                pil_image = pil_image.resize(new_size, Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage
            self.current_photo = ImageTk.PhotoImage(pil_image)
            
            # Update label
            self.image_label.config(image=self.current_photo, text="")
            
        except Exception as e:
            logger.error(f"Error displaying CV image: {e}")
    
    def on_zoom_change(self, value: str) -> None:
        """Handle zoom change event
        
        Args:
            value: New zoom value
        """
        # Redraw current image with new zoom if available
        pass
    
    def reset_zoom(self) -> None:
        """Reset zoom to 100%"""
        self.zoom_var.set(1.0)
    
    def clear_display(self) -> None:
        """Clear image display"""
        self.image_label.config(image="", text="No image loaded")
        self.current_photo = None


class ResultsPanel:
    """Panel for displaying emotion analysis results"""
    
    def __init__(self, parent: tk.Widget):
        """Initialize results panel
        
        Args:
            parent: Parent widget
        """
        self.parent = parent
        self.setup_ui()
    
    def setup_ui(self) -> None:
        """Setup user interface"""
        # Main frame
        self.frame = ttk.Frame(self.parent)
        self.frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Results tree
        self.tree = ttk.Treeview(self.frame, columns=('emotion', 'confidence'), show='tree headings')
        self.tree.heading('#0', text='Face/Emotion')
        self.tree.heading('emotion', text='Dominant Emotion')
        self.tree.heading('confidence', text='Confidence')
        
        self.tree.column('#0', width=150)
        self.tree.column('emotion', width=120)
        self.tree.column('confidence', width=100)
        
        # Scrollbars
        v_scrollbar = ttk.Scrollbar(self.frame, orient=tk.VERTICAL, command=self.tree.yview)
        h_scrollbar = ttk.Scrollbar(self.frame, orient=tk.HORIZONTAL, command=self.tree.xview)
        self.tree.configure(yscrollcommand=v_scrollbar.set, xscrollcommand=h_scrollbar.set)
        
        # Grid layout
        self.tree.grid(row=0, column=0, sticky='nsew')
        v_scrollbar.grid(row=0, column=1, sticky='ns')
        h_scrollbar.grid(row=1, column=0, sticky='ew')
        
        self.frame.grid_rowconfigure(0, weight=1)
        self.frame.grid_columnconfigure(0, weight=1)
        
        # Details frame
        self.details_frame = ttk.LabelFrame(self.frame, text="Emotion Details")
        self.details_frame.grid(row=2, column=0, columnspan=2, sticky='ew', pady=(5, 0))
        
        self.details_text = tk.Text(self.details_frame, height=6, wrap=tk.WORD)
        details_scrollbar = ttk.Scrollbar(self.details_frame, command=self.details_text.yview)
        self.details_text.configure(yscrollcommand=details_scrollbar.set)
        
        self.details_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        details_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Bind selection event
        self.tree.bind('<<TreeviewSelect>>', self.on_selection_change)
    
    def update_results(self, emotion_results: List[Dict[str, Any]]) -> None:
        """Update results display
        
        Args:
            emotion_results: List of emotion analysis results
        """
        try:
            # Clear existing items
            for item in self.tree.get_children():
                self.tree.delete(item)
            
            # Add new results
            for i, result in enumerate(emotion_results):
                face_id = f"Face {i + 1}"
                dominant_emotion = result.get('dominant_emotion', 'unknown')
                confidence = result.get('confidence', 0.0)
                
                # Insert face item
                face_item = self.tree.insert(
                    '', 
                    tk.END, 
                    text=face_id,
                    values=(dominant_emotion, f"{confidence:.1%}")
                )
                
                # Insert emotion details
                emotions = result.get('emotions', {})
                for emotion, score in sorted(emotions.items(), key=lambda x: x[1], reverse=True):
                    self.tree.insert(
                        face_item,
                        tk.END,
                        text=f"  {emotion.title()}",
                        values=('', f"{score:.1%}")
                    )
                
                # Expand face item
                self.tree.item(face_item, open=True)
            
        except Exception as e:
            logger.error(f"Error updating results: {e}")
    
    def on_selection_change(self, event) -> None:
        """Handle selection change in results tree"""
        try:
            selection = self.tree.selection()
            if not selection:
                self.details_text.delete(1.0, tk.END)
                return
            
            item = selection[0]
            # Get item data and display details
            # This could be expanded to show more detailed information
            
        except Exception as e:
            logger.error(f"Error handling selection change: {e}")
    
    def clear_results(self) -> None:
        """Clear all results"""
        for item in self.tree.get_children():
            self.tree.delete(item)
        self.details_text.delete(1.0, tk.END)


class ProgressPanel:
    """Panel for showing batch processing progress"""
    
    def __init__(self, parent: tk.Widget):
        """Initialize progress panel
        
        Args:
            parent: Parent widget
        """
        self.parent = parent
        self.batch_results = []
        self.setup_ui()
    
    def setup_ui(self) -> None:
        """Setup user interface"""
        # Main frame
        self.frame = ttk.Frame(self.parent)
        self.frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Progress info frame
        info_frame = ttk.LabelFrame(self.frame, text="Batch Progress")
        info_frame.pack(fill=tk.X, pady=(0, 5))
        
        # Progress bar
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(info_frame, variable=self.progress_var, length=400)
        self.progress_bar.pack(padx=10, pady=5)
        
        # Status labels
        self.status_label = ttk.Label(info_frame, text="Ready for batch processing")
        self.status_label.pack(pady=(0, 5))
        
        self.count_label = ttk.Label(info_frame, text="0 / 0 files processed")
        self.count_label.pack(pady=(0, 5))
        
        # Control buttons
        button_frame = ttk.Frame(info_frame)
        button_frame.pack(pady=5)
        
        self.cancel_btn = ttk.Button(button_frame, text="Cancel", state=tk.DISABLED)
        self.cancel_btn.pack(side=tk.LEFT, padx=5)
        
        self.save_btn = ttk.Button(button_frame, text="Save Results", state=tk.DISABLED)
        self.save_btn.pack(side=tk.LEFT, padx=5)
        
        # Results list
        results_frame = ttk.LabelFrame(self.frame, text="Processing Results")
        results_frame.pack(fill=tk.BOTH, expand=True, pady=(5, 0))
        
        # Results listbox with scrollbar
        list_frame = ttk.Frame(results_frame)
        list_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.results_listbox = tk.Listbox(list_frame)
        results_scrollbar = ttk.Scrollbar(list_frame, command=self.results_listbox.yview)
        self.results_listbox.configure(yscrollcommand=results_scrollbar.set)
        
        self.results_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        results_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
    
    def start_batch(self, total_files: int) -> None:
        """Start batch processing
        
        Args:
            total_files: Total number of files to process
        """
        self.total_files = total_files
        self.processed_files = 0
        self.batch_results = []
        
        self.progress_var.set(0)
        self.status_label.config(text="Starting batch processing...")
        self.count_label.config(text=f"0 / {total_files} files processed")
        
        self.cancel_btn.config(state=tk.NORMAL)
        self.save_btn.config(state=tk.DISABLED)
        
        self.results_listbox.delete(0, tk.END)
    
    def add_result(self, result: Dict[str, Any]) -> None:
        """Add processing result
        
        Args:
            result: Processing result dictionary
        """
        self.batch_results.append(result)
        self.processed_files += 1
        
        # Update progress
        progress = (self.processed_files / self.total_files) * 100
        self.progress_var.set(progress)
        
        # Update labels
        self.count_label.config(text=f"{self.processed_files} / {self.total_files} files processed")
        self.status_label.config(text=f"Processing: {result['filename']}")
        
        # Add to results list
        faces_count = result.get('faces_detected', 0)
        status_text = f"{result['filename']} - {faces_count} faces detected"
        self.results_listbox.insert(tk.END, status_text)
        self.results_listbox.see(tk.END)  # Scroll to bottom
    
    def complete_batch(self, results: List[Dict[str, Any]]) -> None:
        """Complete batch processing
        
        Args:
            results: Final processing results
        """
        self.batch_results = results
        
        self.progress_var.set(100)
        self.status_label.config(text="Batch processing completed")
        self.count_label.config(text=f"Completed: {len(results)} files processed successfully")
        
        self.cancel_btn.config(state=tk.DISABLED)
        self.save_btn.config(state=tk.NORMAL)
    
    def clear_results(self) -> None:
        """Clear all results"""
        self.batch_results = []
        self.progress_var.set(0)
        self.status_label.config(text="Ready for batch processing")
        self.count_label.config(text="0 / 0 files processed")
        self.results_listbox.delete(0, tk.END)
        
        self.cancel_btn.config(state=tk.DISABLED)
        self.save_btn.config(state=tk.DISABLED)


class SettingsPanel:
    """Panel for application settings"""
    
    def __init__(self, parent: tk.Widget, config_manager):
        """Initialize settings panel
        
        Args:
            parent: Parent widget
            config_manager: Configuration manager instance
        """
        self.parent = parent
        self.config = config_manager
        self.setup_ui()
    
    def setup_ui(self) -> None:
        """Setup user interface"""
        # Main frame
        self.frame = ttk.LabelFrame(self.parent, text="Settings")
        
        # Create notebook for different setting categories
        self.notebook = ttk.Notebook(self.frame)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Detection settings
        self.create_detection_settings()
        
        # Camera settings
        self.create_camera_settings()
        
        # Processing settings
        self.create_processing_settings()
    
    def create_detection_settings(self) -> None:
        """Create detection settings tab"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="Detection")
        
        # Face detection settings
        ttk.Label(frame, text="Scale Factor:").grid(row=0, column=0, sticky='w', pady=2)
        self.scale_factor_var = tk.DoubleVar(value=self.config.get('detection.scale_factor', 1.1))
        ttk.Scale(frame, from_=1.01, to=2.0, variable=self.scale_factor_var).grid(row=0, column=1, sticky='ew', padx=5)
        
        ttk.Label(frame, text="Min Neighbors:").grid(row=1, column=0, sticky='w', pady=2)
        self.min_neighbors_var = tk.IntVar(value=self.config.get('detection.min_neighbors', 5))
        ttk.Scale(frame, from_=1, to=10, variable=self.min_neighbors_var).grid(row=1, column=1, sticky='ew', padx=5)
        
        ttk.Label(frame, text="Max Faces:").grid(row=2, column=0, sticky='w', pady=2)
        self.max_faces_var = tk.IntVar(value=self.config.get('detection.max_faces', 10))
        ttk.Scale(frame, from_=1, to=20, variable=self.max_faces_var).grid(row=2, column=1, sticky='ew', padx=5)
        
        frame.grid_columnconfigure(1, weight=1)
    
    def create_camera_settings(self) -> None:
        """Create camera settings tab"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="Camera")
        
        ttk.Label(frame, text="Device ID:").grid(row=0, column=0, sticky='w', pady=2)
        self.device_id_var = tk.IntVar(value=self.config.get('camera.device_id', 0))
        ttk.Entry(frame, textvariable=self.device_id_var, width=10).grid(row=0, column=1, sticky='w', padx=5)
        
        ttk.Label(frame, text="FPS:").grid(row=1, column=0, sticky='w', pady=2)
        self.fps_var = tk.IntVar(value=self.config.get('camera.fps', 30))
        ttk.Scale(frame, from_=5, to=60, variable=self.fps_var).grid(row=1, column=1, sticky='ew', padx=5)
        
        ttk.Label(frame, text="Width:").grid(row=2, column=0, sticky='w', pady=2)
        self.width_var = tk.IntVar(value=self.config.get('camera.width', 640))
        ttk.Entry(frame, textvariable=self.width_var, width=10).grid(row=2, column=1, sticky='w', padx=5)
        
        ttk.Label(frame, text="Height:").grid(row=3, column=0, sticky='w', pady=2)
        self.height_var = tk.IntVar(value=self.config.get('camera.height', 480))
        ttk.Entry(frame, textvariable=self.height_var, width=10).grid(row=3, column=1, sticky='w', padx=5)
        
        frame.grid_columnconfigure(1, weight=1)
    
    def create_processing_settings(self) -> None:
        """Create processing settings tab"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="Processing")
        
        ttk.Label(frame, text="Confidence Threshold:").grid(row=0, column=0, sticky='w', pady=2)
        self.confidence_var = tk.DoubleVar(value=self.config.get('emotion.confidence_threshold', 0.5))
        ttk.Scale(frame, from_=0.0, to=1.0, variable=self.confidence_var).grid(row=0, column=1, sticky='ew', padx=5)
        
        ttk.Label(frame, text="Batch Size:").grid(row=1, column=0, sticky='w', pady=2)
        self.batch_size_var = tk.IntVar(value=self.config.get('processing.batch_size', 10))
        ttk.Scale(frame, from_=1, to=50, variable=self.batch_size_var).grid(row=1, column=1, sticky='ew', padx=5)
        
        ttk.Label(frame, text="Max Workers:").grid(row=2, column=0, sticky='w', pady=2)
        self.workers_var = tk.IntVar(value=self.config.get('processing.max_workers', 4))
        ttk.Scale(frame, from_=1, to=8, variable=self.workers_var).grid(row=2, column=1, sticky='ew', padx=5)
        
        # Auto-save checkbox
        self.auto_save_var = tk.BooleanVar(value=self.config.get('gui.auto_save_results', True))
        ttk.Checkbutton(frame, text="Auto-save results", variable=self.auto_save_var).grid(row=3, column=0, columnspan=2, sticky='w', pady=5)
        
        frame.grid_columnconfigure(1, weight=1)
    
    def grid(self, **kwargs) -> None:
        """Grid the settings panel"""
        self.frame.grid(**kwargs)
    
    def get_settings(self) -> Dict[str, Any]:
        """Get current settings values
        
        Returns:
            Dictionary of current settings
        """
        return {
            'detection': {
                'scale_factor': self.scale_factor_var.get(),
                'min_neighbors': self.min_neighbors_var.get(),
                'max_faces': self.max_faces_var.get()
            },
            'camera': {
                'device_id': self.device_id_var.get(),
                'fps': self.fps_var.get(),
                'width': self.width_var.get(),
                'height': self.height_var.get()
            },
            'processing': {
                'confidence_threshold': self.confidence_var.get(),
                'batch_size': self.batch_size_var.get(),
                'max_workers': self.workers_var.get()
            },
            'gui': {
                'auto_save_results': self.auto_save_var.get()
            }
        }
