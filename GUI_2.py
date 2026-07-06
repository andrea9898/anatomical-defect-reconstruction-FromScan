import tkinter as tk
import customtkinter as ctk
from tkinter import filedialog
import threading
import os
import sys
import pyvista as pv
from pyvistaqt import BackgroundPlotter # Opzionale: per visualizzazione interattiva esterna
import numpy as np
import importlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# Import dei tuoi moduli dal FullCode
from Identificazione_difetto import identify_defect_with_pointnet
from Allineamento_rigido import rigid_registration
import Allineamento_NonRigido
import Estrazione_volume
import slicer_multimaterial

class CraniumApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Recupero dimensioni dello schermo
        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()

        # Definisco la larghezza della GUI (es. 350 pixel)
        gui_width = 350
        plotter_width = screen_width - (gui_width+8)

        # Configurazione Finestra GUI (Sinistra)
        self.title("Cranium Pipeline")
        self.geometry(f"{gui_width}x{screen_height-70}+0+0")
        # Configurazione Finestra Plotter (Destra)
        self.plotter = BackgroundPlotter(title="Visualizzatore 3D Cranium")
        self.plotter.set_background("#2B2B2B")
        self.plotter.enable_eye_dome_lighting()
        
        # Posizionamento preciso del plotter a fianco della GUI
        self.plotter.window_size = (plotter_width, screen_height-70)
        self.plotter.app_window.move(gui_width+8, 0)

        # --- STATO DELL'APPLICAZIONE ---
        self.path_sano = r"C:\Users\andre\OneDrive - University of Pisa\Dottorato\Svizzera\Progetto\Neural Network\Cranio\Sani\Sano1_Caucasian_unif.stl"
        self.path_malato = None
        self.pv_malato = None
        self.pv_sano = None
        self.q_defect_auto = None
        self.defect_indices = None
        self.volume_smoothed = None
        self.patch_sano = None
        self.mean_normal = None
        self.multi = False
        self.A_orig = None 
        self.B_orig = None 
        self.C_orig = None
        
        self.setup_ui()

    def setup_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # --- SIDEBAR (CONTROLLI) ---
        self.sidebar = ctk.CTkFrame(self, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        ctk.CTkLabel(self.sidebar, text="Pipeline Comandi", font=("Roboto", 20, "bold")).pack(pady=(20, 10))

        # separatore visivo
        ctk.CTkFrame(self.sidebar, height=2, fg_color="gray").pack(fill="x", padx=20, pady=10)

        # Pulsanti di Caricamento
        self.btn_load_malato = ctk.CTkButton(self.sidebar, text="Load scan", command=self.load_malato, fg_color="#3A86FF")
        self.btn_load_malato.pack(pady=10, padx=20, fill="x")

        # Pulsanti Pipeline
        self.btn_pointnet = ctk.CTkButton(self.sidebar, text="Identify defect (PointNet++)", command=self.run_pointnet, state="disabled", fg_color="#C6C5C5")
        self.btn_pointnet.pack(pady=10, padx=20, fill="x")

        self.btn_rigid = ctk.CTkButton(self.sidebar, text="Coars alignment", command=self.run_rigid, state="disabled", fg_color="#C6C5C5")
        self.btn_rigid.pack(pady=10, padx=20, fill="x")

        self.btn_non_rigid = ctk.CTkButton(self.sidebar, text="Fine alignment", command=self.run_non_rigid, state="disabled", fg_color="#C6C5C5")
        self.btn_non_rigid.pack(pady=10, padx=20, fill="x")

        self.btn_volume = ctk.CTkButton(self.sidebar, text="Volume extraction", command=self.run_volume_extraction, state="disabled", fg_color="#C6C5C5")
        self.btn_volume.pack(pady=10, padx=20, fill="x")

        self.check_multi = ctk.CTkCheckBox(self.sidebar, text="Slicing Multi-materiale", command=self.toggle_multi,font=("Roboto", 12))
        self.check_multi.pack(pady=(10, 0), padx=20, anchor="w")
        
        self.btn_slicing = ctk.CTkButton(self.sidebar, text="Slice volume", command=self.run_slicing, state="disabled", fg_color="#C6C5C5")
        self.btn_slicing.pack(pady=10, padx=20, fill="x")

        self.btn_export_gcode = ctk.CTkButton(self.sidebar, text="Export G-code", command=self.run_export_gcode, state="disabled", fg_color="#C6C5C5")
        self.btn_export_gcode.pack(pady=10, padx=20, fill="x")

        # Barra di Log ---
        ctk.CTkLabel(self.sidebar, text="Log Sistema:", font=("Roboto", 12)).pack(pady=(20, 0), padx=20, anchor="w")
        self.status_box = ctk.CTkTextbox(self.sidebar, height=200)
        self.status_box.pack(pady=(5, 20), padx=20, fill="both", expand=True)
        self.log("Sistema pronto. Caricare i file STL.")

        # Barra di Avanzamento ---
        self.progress_bar = ctk.CTkProgressBar(
            self.sidebar, 
            orientation="horizontal",
            height=15,                
            corner_radius=5,          
            fg_color="#3D3D3D",       
            progress_color="#3D3D3D"  
        )
        self.progress_bar.pack(pady=(0, 20), padx=20, fill="x")
        self.progress_bar.set(0)

    def log(self, text):
        self.status_box.insert("end", f">> {text}\n")
        self.status_box.see("end")

    def update_progress_ui(self, value):
        #Aggiorna la barra in modo sicuro dal thread principale
        self.after(0, lambda: self.progress_bar.set(value))
    
    def update_progress_ui(self, value):
        # Aggiorna la barra e ripristina il colore se il valore è > 0
        if value > 0:
            self.after(0, lambda: self.progress_bar.configure(progress_color="#57BF31"))
        else:
            self.after(0, lambda: self.progress_bar.configure(progress_color="#3D3D3D"))
        self.after(0, lambda: self.progress_bar.set(value))

    # --- CALLBACKS ---

    # LOAD STL
    def load_malato(self):
        self.progress_bar.set(0)
        path = filedialog.askopenfilename(filetypes=[("STL files", "*.stl")])
        if path:
            self.path_malato = path
            self.pv_malato = pv.read(path)
            #plot
            self.plotter.add_mesh(self.pv_malato, label="Scan", color='red')
            self.plotter.add_legend()
            self.plotter.reset_camera()
            self.plotter.show()
            #
            self.btn_load_malato.configure(fg_color="#57BF31")
            self.btn_pointnet.configure(state="normal", fg_color="#3A86FF")
            self.btn_rigid.configure(state="disabled", fg_color="#C6C5C5")
            self.btn_non_rigid.configure(state="disabled", fg_color="#C6C5C5")
            self.btn_volume.configure(state="disabled", fg_color="#C6C5C5")
            self.btn_slicing.configure(state="disabled", fg_color="#C6C5C5")

    # DEFECT IDENTIFICATION
    def run_pointnet(self):
        self.log("Avvio PointNet++... attendere.")
        self.progress_bar.set(0)
        threading.Thread(target=self._thread_pointnet, daemon=True).start()

    def _thread_pointnet(self):
        try:
            PATH_RETE = r"C:\Users\andre\OneDrive - University of Pisa\Dottorato\Svizzera\Progetto\Neural Network\Pointnet_Pointnet2_pytorch"
            PATH_CHECKPOINT = os.path.join(PATH_RETE, 'log', 'part_seg', 'cranium_26_03_CurvatureABS_PCA_batch10_rotZ_rot20deg_8kPoints', 'checkpoints', 'best_model.pth')
            if PATH_RETE not in sys.path:
                sys.path.append(PATH_RETE)
                sys.path.append(os.path.join(PATH_RETE, 'models'))
            MODEL = importlib.import_module('pointnet2_part_seg_msg_Curvature')
            q_defect,_,_,indices = identify_defect_with_pointnet(self.pv_malato, PATH_CHECKPOINT, MODEL, erode_step=1)
            self.q_defect_auto = q_defect
            self.defect_indices = indices
            self.log("Difetto identificato con successo.")
            self.after(0, lambda: self.update_plot_pointnet(q_defect))
            self.after(0, lambda: self.btn_rigid.configure(state="normal", fg_color="#3A86FF"))
            self.after(0, lambda: self.btn_pointnet.configure(fg_color="#57BF31"))
        except Exception as e:
            self.log(f"Errore PointNet: {str(e)}")

    def update_plot_pointnet(self, q_defect):
        self.plotter.clear()
        self.plotter.remove_legend()
        self.plotter.add_mesh(self.pv_malato, label="Scan", color='red')
        self.plotter.add_points(q_defect, color='yellow', point_size=5, label="Defect")
        self.plotter.add_legend()
        self.plotter.show()

    # RIGID REGISTRATION
    def run_rigid(self):
        self.log("Esecuzione Allineamento Rigido...")
        self.progress_bar.set(0)
        threading.Thread(target=self._thread_rigid, daemon=True).start()

    def _thread_rigid(self):
        try:
            # Parametri fissi dal tuo FullCode
            v_size, n_points, m_dist = 2, 3000, 20.0
            script_dir = os.path.dirname(os.path.abspath(__file__))
            path_malato1 = os.path.join(script_dir, "temporary.stl")
            self.pv_sano, self.pv_malato = rigid_registration(self.path_sano, self.path_malato, path_malato1, self.defect_indices, v_size, n_points, m_dist, callback=self.update_progress_ui)
            self.log("Allineamento rigido completato.")
            self.update_progress_ui(1.0)
            self.after(0, lambda: self.update_plot_rigid())
            self.after(0, lambda: self.btn_non_rigid.configure(state="normal", fg_color="#3A86FF"))
            self.after(0, lambda: self.btn_rigid.configure(fg_color="#57BF31"))
            self.update_progress_ui(0.0)
        except Exception as e:
            self.log(f"Errore Allineamento: {str(e)}")
            self.update_progress_ui(0)

    def update_plot_rigid(self):
        self.plotter.clear()
        self.plotter.remove_legend()
        self.plotter.add_mesh(self.pv_malato, label="Scan", color='red')
        self.plotter.add_mesh(self.pv_sano, label="Healty aligned", color="#23912E")
        self.plotter.show()

    # NON RIGID REGISTRATION
    def run_non_rigid(self):
        self.log("Avvio TPS (Non Rigido)...")
        self.update_progress_ui(0.0)
        threading.Thread(target=self._thread_non_rigid, daemon=True).start()

    def _thread_non_rigid(self):
        try:
            self.pv_sano,_,_, self.mean_normal = Allineamento_NonRigido.non_rigid_registration(self.pv_sano, self.pv_malato, self.q_defect_auto, 5000, callback=self.update_progress_ui)
            self.log("Registrazione non rigida completata.")
            self.update_progress_ui(1.0)
            self.after(0, lambda: self.update_plot_non_rigid())
            self.after(0, lambda: self.btn_volume.configure(state="normal", fg_color="#3A86FF"))
            self.after(0, lambda: self.btn_non_rigid.configure(fg_color="#57BF31"))
            self.update_progress_ui(0.0)
        except Exception as e:
            self.log(f"Errore: {str(e)}")

    def update_plot_non_rigid(self):
        self.plotter.clear()
        self.plotter.remove_legend()
        self.plotter.add_mesh(self.pv_malato, label="Scan", color='red')
        self.plotter.add_mesh(self.pv_sano, label="Healty registered", color="#23912E")
        self.plotter.show()

    # VOLUME EXTRACTION
    def run_volume_extraction(self):
        self.log("Generazione Volume Ricostruito...")
        self.update_progress_ui(0.0)
        threading.Thread(target=self._thread_volume, daemon=True).start()

    def _thread_volume(self):
        try:
            self.volume_smoothed, self.patch_sano = Estrazione_volume.extract_volume(self.pv_sano, self.pv_malato, self.q_defect_auto)
            self.log("Volume completato.")
            self.after(0, lambda: self.update_plot_volume())
            self.after(0, lambda: self.btn_slicing.configure(state="normal", fg_color="#3A86FF"))
            self.after(0, lambda: self.btn_volume.configure(fg_color="#57BF31"))
        except Exception as e:
            self.log(f"Errore Volume: {str(e)}")

    def update_plot_volume(self):
        self.plotter.clear()
        self.plotter.remove_legend()
        self.plotter.add_mesh(self.pv_malato, label="Scan", color='red')
        self.plotter.add_mesh(self.volume_smoothed, label="Volume reconstructed", color="#23912E")
        self.plotter.show()

    # SLICING
    def run_slicing(self):
        self.log("Slicing Volume Ricostruito...")
        self.update_progress_ui(0.0)
        threading.Thread(target=self._thread_slicing, daemon=True).start()

    def toggle_multi(self):
        self.multi = self.check_multi.get() == 1
        mode = "Multi-materiale" if self.multi else "Standard"
        self.log(f"Modalità slicing impostata su: {mode}")
    
    def _thread_slicing(self):
        try:
            self.update_progress_ui(0.5)
            results = slicer_multimaterial.oriented_slicing(self.volume_smoothed,self.patch_sano,self.mean_normal,self.multi)
            if self.multi:
                self.A_orig, self.B_orig, self.C_orig, self.A_orig2, self.B_orig2, self.C_orig2 = results
                self.log("Slicing Multi-materiale completato.")
            else:
                self.A_orig, self.B_orig, self.C_orig = results
                self.log("Slicing Standard completato.")
            self.update_progress_ui(1.0)
            self.after(0, lambda: self.update_plot_slicing())
            self.after(0, lambda: self.btn_slicing.configure(fg_color="#57BF31"))
            self.after(0, lambda: self.btn_export_gcode.configure(state="normal", fg_color="#3A86FF"))
            self.update_progress_ui(0.0)
        except Exception as e:
            self.log(f"Errore Volume: {str(e)}")
            self.update_progress_ui(0)

    def _create_line_mesh(self, points):
        if points is None or len(points) < 2:
            return None
        cells = np.full((1, len(points) + 1), len(points), dtype=np.int_)
        cells[0, 1:] = np.arange(len(points))
        return pv.PolyData(points, lines=cells)

    def update_plot_slicing(self):
        self.plotter.clear()
        self.plotter.remove_legend()
        self.plotter.add_mesh(self.pv_malato, label="Scan", color='#4682B4', opacity=0.6)
        # Plot Materiale 1 (o unico materiale)
        line_a = self._create_line_mesh(self.A_orig)
        line_b = self._create_line_mesh(self.B_orig)
        line_c = self._create_line_mesh(self.C_orig)
        if line_a:self.plotter.add_mesh(line_a, '#4682B4', line_width=3)
        if line_b:self.plotter.add_mesh(line_b, "#075BA0", line_width=3)
        if line_c:self.plotter.add_mesh(line_c, "#075BA0", line_width=3)
        # Plot Materiale 2 (se esiste)
        if self.multi and hasattr(self, 'A_orig2'):
            line_a2 = self._create_line_mesh(self.A_orig2)
            line_b2 = self._create_line_mesh(self.B_orig2)
            line_c2 = self._create_line_mesh(self.C_orig2)
            if line_a2: self.plotter.add_mesh(line_a2, "#CC5353", line_width=3)
            if line_b2: self.plotter.add_mesh(line_b2, "#BE2525", line_width=3)
            if line_c2: self.plotter.add_mesh(line_c2, "#BE2525", line_width=3)
        self.plotter.add_legend()
        self.plotter.reset_camera()
        self.plotter.show()

    # ESPORTAZIONE G-CODE
    def run_export_gcode(self):
        self.log("Generazione G-code in Matlab...")
        self.update_progress_ui(0.0)
        threading.Thread(target=self._thread_export_gcode, daemon=True).start()

    def _thread_export_gcode(self):
        try:
            self.update_progress_ui(0.3)
            json = slicer_multimaterial.extract_gcode()
            if json:
                self.update_progress_ui(1.0)
                self.log("G-code generato con successo.")
                self.after(0, lambda: self.save_gcode_file(json))
                self.after(0, lambda: self.btn_export_gcode.configure(fg_color="#57BF31"))
                self.update_progress_ui(0)
            else:
                self.log("Errore durante la generazione del G-code in Matlab.")
                self.update_progress_ui(0)
        except Exception as e:
            self.log(f"Errore Esportazione: {str(e)}")
            self.update_progress_ui(0)
    
    def save_gcode_file(self, content):
        filepath = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json")],
            title="Salva Traiettoria G-code")
        if filepath:
            with open(filepath, 'w') as f:
                f.write(content)
            self.log(f"File salvato: {os.path.basename(filepath)}")
                
                                
if __name__ == "__main__":
    app = CraniumApp()
    app.mainloop()