"""Dialog boxes for the application"""

import tkinter as tk
from tkinter import ttk, messagebox
from typing import Dict, Any


class AboutDialog:
    """About dialog showing application information"""
    
    def __init__(self, parent: tk.Widget, config_manager):
        """Initialize about dialog
        
        Args:
            parent: Parent widget
            config_manager: Configuration manager instance
        """
        self.parent = parent
        self.config = config_manager
        self.dialog = tk.Toplevel(parent)
        self.setup_dialog()
    
    def setup_dialog(self) -> None:
        """Setup dialog window"""
        self.dialog.title("About")
        self.dialog.geometry("400x300")
        self.dialog.resizable(False, False)
        self.dialog.grab_set()  # Make dialog modal
        
        # Center dialog on parent
        self.dialog.transient(self.parent)
        self.center_dialog()
        
        # Main frame
        main_frame = ttk.Frame(self.dialog)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # App info
        app_name = self.config.get('app.name', 'Emotion Detection App')
        app_version = self.config.get('app.version', '1.0.0')
        
        ttk.Label(main_frame, text=app_name, font=('TkDefaultFont', 16, 'bold')).pack(pady=(0, 10))
        ttk.Label(main_frame, text=f"Version {app_version}").pack(pady=(0, 20))
        
        # Description
        description = """
        Real-time emotion detection application using computer vision
        and machine learning techniques.
        
        Features:
        • Real-time camera emotion detection
        • Batch image processing
        • Multiple emotion recognition
        • Export results to CSV/JSON
        
        Built with OpenCV, DeepFace, and Tkinter
        """
        
        text_widget = tk.Text(main_frame, height=10, wrap=tk.WORD, font=('TkDefaultFont', 9))
        text_widget.insert(tk.END, description.strip())
        text_widget.config(state=tk.DISABLED)
        text_widget.pack(fill=tk.BOTH, expand=True, pady=(0, 20))
        
        # Close button
        ttk.Button(main_frame, text="Close", command=self.dialog.destroy).pack()
    
    def center_dialog(self) -> None:
        """Center dialog on parent window"""
        self.dialog.update_idletasks()
        
        parent_x = self.parent.winfo_rootx()
        parent_y = self.parent.winfo_rooty()
        parent_width = self.parent.winfo_width()
        parent_height = self.parent.winfo_height()
        
        dialog_width = self.dialog.winfo_reqwidth()
        dialog_height = self.dialog.winfo_reqheight()
        
        x = parent_x + (parent_width // 2) - (dialog_width // 2)
        y = parent_y + (parent_height // 2) - (dialog_height // 2)
        
        self.dialog.geometry(f"+{x}+{y}")


class SettingsDialog:
    """Settings configuration dialog"""
    
    def __init__(self, parent: tk.Widget, config_manager):
        """Initialize settings dialog
        
        Args:
            parent: Parent widget
            config_manager: Configuration manager instance
        """
        self.parent = parent
        self.config = config_manager
        self.dialog = tk.Toplevel(parent)
        self.changes_made = False
        self.setup_dialog()
    
    def setup_dialog(self) -> None:
        """Setup dialog window"""
        self.dialog.title("Settings")
        self.dialog.geometry("500x600")
        self.dialog.grab_set()
        self.dialog.transient(self.parent)
        
        # Main frame
        main_frame = ttk.Frame(self.dialog)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Create notebook for settings categories
        notebook = ttk.Notebook(main_frame)
        notebook.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        # Create setting tabs
        self.create_detection_tab(notebook)
        self.create_emotion_tab(notebook)
        self.create_camera_tab(notebook)
        self.create_gui_tab(notebook)
        
        # Button frame
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X)
        
        ttk.Button(button_frame, text="OK", command=self.save_settings).pack(side=tk.RIGHT, padx=(5, 0))
        ttk.Button(button_frame, text="Cancel", command=self.dialog.destroy).pack(side=tk.RIGHT)
        ttk.Button(button_frame, text="Apply", command=self.apply_settings).pack(side=tk.RIGHT, padx=(0, 5))
        ttk.Button(button_frame, text="Reset", command=self.reset_settings).pack(side=tk.LEFT)
    
    def create_detection_tab(self, notebook: ttk.Notebook) -> None:
        """Create detection settings tab"""
        frame = ttk.Frame(notebook)
        notebook.add(frame, text="Face Detection")
        
        # Detection method
        ttk.Label(frame, text="Detection Method:").grid(row=0, column=0, sticky='w', pady=5)
        self.detection_method_var = tk.StringVar(value="haar")
        method_combo = ttk.Combobox(frame, textvariable=self.detection_method_var, values=["haar", "dnn"])
        method_combo.grid(row=0, column=1, sticky='ew', padx=(5, 0), pady=5)
        
        # Scale factor
        ttk.Label(frame, text="Scale Factor:").grid(row=1, column=0, sticky='w', pady=5)
        self.scale_factor_var = tk.DoubleVar(value=self.config.get('detection.scale_factor', 1.1))
        scale_frame = ttk.Frame(frame)
        scale_frame.grid(row=1, column=1, sticky='ew', padx=(5, 0), pady=5)
        ttk.Scale(scale_frame, from_=1.01, to=2.0, variable=self.scale_factor_var).pack(fill=tk.X)
        ttk.Label(scale_frame, textvariable=self.scale_factor_var).pack()
        
        # Min neighbors
        ttk.Label(frame, text="Min Neighbors:").grid(row=2, column=0, sticky='w', pady=5)
        self.min_neighbors_var = tk.IntVar(value=self.config.get('detection.min_neighbors', 5))
        ttk.Spinbox(frame, from_=1, to=10, textvariable=self.min_neighbors_var, width=10).grid(row=2, column=1, sticky='w', padx=(5, 0), pady=5)
        
        # Max faces
        ttk.Label(frame, text="Max Faces:").grid(row=3, column=0, sticky='w', pady=5)
        self.max_faces_var = tk.IntVar(value=self.config.get('detection.max_faces', 10))
        ttk.Spinbox(frame, from_=1, to=50, textvariable=self.max_faces_var, width=10).grid(row=3, column=1, sticky='w', padx=(5, 0), pady=5)
        
        frame.grid_columnconfigure(1, weight=1)
    
    def create_emotion_tab(self, notebook: ttk.Notebook) -> None:
        """Create emotion analysis settings tab"""
        frame = ttk.Frame(notebook)
        notebook.add(frame, text="Emotion Analysis")
        
        # Confidence threshold
        ttk.Label(frame, text="Confidence Threshold:").grid(row=0, column=0, sticky='w', pady=5)
        self.confidence_var = tk.DoubleVar(value=self.config.get('emotion.confidence_threshold', 0.5))
        conf_frame = ttk.Frame(frame)
        conf_frame.grid(row=0, column=1, sticky='ew', padx=(5, 0), pady=5)
        ttk.Scale(conf_frame, from_=0.0, to=1.0, variable=self.confidence_var).pack(fill=tk.X)
        ttk.Label(conf_frame, textvariable=self.confidence_var).pack()
        
        # Backend selection
        ttk.Label(frame, text="Backend:").grid(row=1, column=0, sticky='w', pady=5)
        self.backend_var = tk.StringVar(value=self.config.get('emotion.backend', 'opencv'))
        backend_combo = ttk.Combobox(frame, textvariable=self.backend_var, values=["opencv", "tensorflow", "pytorch"])
        backend_combo.grid(row=1, column=1, sticky='ew', padx=(5, 0), pady=5)
        
        frame.grid_columnconfigure(1, weight=1)
    
    def create_camera_tab(self, notebook: ttk.Notebook) -> None:
        """Create camera settings tab"""
        frame = ttk.Frame(notebook)
        notebook.add(frame, text="Camera")
        
        # Device ID
        ttk.Label(frame, text="Device ID:").grid(row=0, column=0, sticky='w', pady=5)
        self.device_id_var = tk.IntVar(value=self.config.get('camera.device_id', 0))
        ttk.Spinbox(frame, from_=0, to=10, textvariable=self.device_id_var, width=10).grid(row=0, column=1, sticky='w', padx=(5, 0), pady=5)
        
        # Resolution
        ttk.Label(frame, text="Width:").grid(row=1, column=0, sticky='w', pady=5)
        self.width_var = tk.IntVar(value=self.config.get('camera.width', 640))
        ttk.Entry(frame, textvariable=self.width_var, width=10).grid(row=1, column=1, sticky='w', padx=(5, 0), pady=5)
        
        ttk.Label(frame, text="Height:").grid(row=2, column=0, sticky='w', pady=5)
        self.height_var = tk.IntVar(value=self.config.get('camera.height', 480))
        ttk.Entry(frame, textvariable=self.height_var, width=10).grid(row=2, column=1, sticky='w', padx=(5, 0), pady=5)
        
        # FPS
        ttk.Label(frame, text="FPS:").grid(row=3, column=0, sticky='w', pady=5)
        self.fps_var = tk.IntVar(value=self.config.get('camera.fps', 30))
        ttk.Scale(frame, from_=5, to=60, variable=self.fps_var).grid(row=3, column=1, sticky='ew', padx=(5, 0), pady=5)
        
        frame.grid_columnconfigure(1, weight=1)
    
    def create_gui_tab(self, notebook: ttk.Notebook) -> None:
        """Create GUI settings tab"""
        frame = ttk.Frame(notebook)
        notebook.add(frame, text="Interface")
        
        # Auto-save results
        self.auto_save_var = tk.BooleanVar(value=self.config.get('gui.auto_save_results', True))
        ttk.Checkbutton(frame, text="Auto-save batch results", variable=self.auto_save_var).grid(row=0, column=0, sticky='w', pady=5)
        
        # Theme selection (placeholder)
        ttk.Label(frame, text="Theme:").grid(row=1, column=0, sticky='w', pady=5)
        self.theme_var = tk.StringVar(value=self.config.get('gui.theme', 'default'))
        theme_combo = ttk.Combobox(frame, textvariable=self.theme_var, values=["default", "dark", "light"])
        theme_combo.grid(row=1, column=1, sticky='ew', padx=(5, 0), pady=5)
        
        frame.grid_columnconfigure(1, weight=1)
    
    def apply_settings(self) -> None:
        """Apply current settings without closing dialog"""
        try:
            # Update configuration
            self.config.set('detection.scale_factor', self.scale_factor_var.get())
            self.config.set('detection.min_neighbors', self.min_neighbors_var.get())
            self.config.set('detection.max_faces', self.max_faces_var.get())
            
            self.config.set('emotion.confidence_threshold', self.confidence_var.get())
            self.config.set('emotion.backend', self.backend_var.get())
            
            self.config.set('camera.device_id', self.device_id_var.get())
            self.config.set('camera.width', self.width_var.get())
            self.config.set('camera.height', self.height_var.get())
            self.config.set('camera.fps', self.fps_var.get())
            
            self.config.set('gui.auto_save_results', self.auto_save_var.get())
            self.config.set('gui.theme', self.theme_var.get())
            
            self.changes_made = True
            messagebox.showinfo("Settings", "Settings applied successfully!")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error applying settings: {e}")
    
    def save_settings(self) -> None:
        """Save settings and close dialog"""
        self.apply_settings()
        if self.changes_made:
            self.config.save_config()
        self.dialog.destroy()
    
    def reset_settings(self) -> None:
        """Reset settings to defaults"""
        if messagebox.askyesno("Reset Settings", "Reset all settings to defaults?"):
            # Reset to default values
            self.scale_factor_var.set(1.1)
            self.min_neighbors_var.set(5)
            self.max_faces_var.set(10)
            self.confidence_var.set(0.5)
            self.backend_var.set('opencv')
            self.device_id_var.set(0)
            self.width_var.set(640)
            self.height_var.set(480)
            self.fps_var.set(30)
            self.auto_save_var.set(True)
            self.theme_var.set('default')


class ErrorDialog:
    """Error dialog for displaying error messages"""
    
    def __init__(self, parent: tk.Widget, title: str, message: str):
        """Initialize error dialog
        
        Args:
            parent: Parent widget
            title: Error dialog title
            message: Error message
        """
        messagebox.showerror(title, message, parent=parent)


class ProgressDialog:
    """Progress dialog for long-running operations"""
    
    def __init__(self, parent: tk.Widget, title: str, message: str):
        """Initialize progress dialog
        
        Args:
            parent: Parent widget
            title: Dialog title
            message: Initial message
        """
        self.parent = parent
        self.dialog = tk.Toplevel(parent)
        self.cancelled = False
        self.setup_dialog(title, message)
    
    def setup_dialog(self, title: str, message: str) -> None:
        """Setup dialog window"""
        self.dialog.title(title)
        self.dialog.geometry("400x150")
        self.dialog.resizable(False, False)
        self.dialog.grab_set()
        self.dialog.transient(self.parent)
        
        # Main frame
        main_frame = ttk.Frame(self.dialog)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Message label
        self.message_label = ttk.Label(main_frame, text=message)
        self.message_label.pack(pady=(0, 10))
        
        # Progress bar
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(main_frame, variable=self.progress_var, length=300)
        self.progress_bar.pack(pady=(0, 10))
        
        # Cancel button
        ttk.Button(main_frame, text="Cancel", command=self.cancel).pack()
        
        # Handle window close
        self.dialog.protocol("WM_DELETE_WINDOW", self.cancel)
    
    def update_progress(self, progress: float, message: str = "") -> None:
        """Update progress bar and message
        
        Args:
            progress: Progress value (0.0 to 1.0)
            message: Optional new message
        """
        self.progress_var.set(progress * 100)
        if message:
            self.message_label.config(text=message)
        self.dialog.update_idletasks()
    
    def cancel(self) -> None:
        """Cancel operation and close dialog"""
        self.cancelled = True
        self.dialog.destroy()
    
    def close(self) -> None:
        """Close dialog"""
        self.dialog.destroy()
