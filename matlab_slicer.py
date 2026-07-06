import matlab.engine as m_engine
import os

# Variabile globale per l'engine di Matlab
matlab_eng = None

# Stato globale per memorizzare i dati intermedi
matlab_data = {
    'TR': None,
    'vertex': None,
    'faces': None,
    'point': None,
    'A_true': None,  
    'B_true': None,  
    'C_true': None   
}

def start_matlab_engine():
    """Avvia il motore di Matlab se non è già attivo."""
    global matlab_eng
    if matlab_eng is None:
        try:
            # Tenta di connettersi a un motore esistente o avviarne uno nuovo
            # L'avvio può richiedere diversi secondi
            matlab_eng = m_engine.start_matlab()
            matlab_scripts_path = r"C:\Users\andre\OneDrive - University of Pisa\Dottorato\Svizzera\Progetto\CODES_cranio\Code_v11_Stampa\Matlab_Scripts"
            matlab_eng.addpath(matlab_scripts_path, nargout=0)
            matlab_eng.cd(matlab_scripts_path, nargout=0)
            matlab_eng.rehash(nargout=0)
            print("INFO: Matlab Engine avviato con successo.")
            return True
        except Exception as e:
            print(f"ERRORE: Impossibile avviare Matlab Engine. Assicurati che Matlab sia installato e configurato. Errore: {e}")
            matlab_eng = None
            return False
    return True


def load_stl_step(stl_filepath):
    """Passa il percorso STL a Matlab e carica TR, vertex, faces."""
    global matlab_eng, matlab_data
    if matlab_eng is None and not start_matlab_engine():
        return False
    try:
        # Pulisci i dati precedenti
        matlab_data['TR'] = None
        matlab_data['vertex'] = None
        matlab_data['faces'] = None
        # Chiama la funzione Matlab con nargout=3 per i tre output
        TR, vertex, faces = matlab_eng.FUNC_load_stl_data(stl_filepath, nargout=3)
        matlab_data['TR'] = TR
        matlab_data['vertex'] = vertex
        matlab_data['faces'] = faces
        print("INFO: Caricamento STL completato.")
        return True
    except m_engine.MatlabExecutionError as e:
        print(f"ERRORE di esecuzione Matlab: {e}")
        return False
    except Exception as e:
        print(f"ERRORE Python/Matlab: {e}")
        return False


def on_load_stl_surface(stl_filepath):
    """Passa il percorso STL a Matlab e carica TR, vertex, faces."""
    global matlab_eng, matlab_data
    if matlab_eng is None and not start_matlab_engine():
        return False
    try:
        # Pulisci i dati precedenti
        matlab_data['TR'] = None
        matlab_data['vertex'] = None
        matlab_data['faces'] = None
        # Chiama la funzione Matlab con nargout=3 per i tre output
        TR, vertex, faces = matlab_eng.FUNC_load_project_stl_surface(stl_filepath, nargout=3)
        matlab_data['TR'] = TR
        matlab_data['vertex'] = vertex
        matlab_data['faces'] = faces
        print("INFO: STL generato correttamente.")
        return True
    except m_engine.MatlabExecutionError as e:
        print(f"ERRORE di esecuzione Matlab nel caricamento STL: {e}")
        return False
    except Exception as e:
        print(f"ERRORE Python/Matlab nel caricamento STL: {e}")
        return False


def run_slicing_step(**params):
    """Esegue lo slicing usando i dati caricati e i parametri dalla GUI."""
    global matlab_eng, matlab_data
    if matlab_eng is None and not start_matlab_engine():
        return False
    if matlab_data['faces'] is None or matlab_data['vertex'] is None:
        print("ERRORE: Dati STL non caricati. Eseguire 'Load STL' prima.")
        return False
        
    try:
        print("INFO: Avvio dello slicing...")
        
        # Chiamata alla funzione Matlab con i dati e i parametri
        point, A_true, B_true, C_true = matlab_eng.FUNC_run_slicing(
            matlab_data['faces'], matlab_data['vertex'], params['wallLineCountTop'], params['TopLayers'], params['WallLineCountBottom'], 
            params['BottomLayers'], params['LayerHeightmm'], params['LineWidthmm'], 
            params['InfillDensity_2'], params['InfillDensity'], params['NonPlanarOffsetmm'], 
            params['PlanarOffsetmm'], params['InfillOverlap_2'], params['InfillOrientation_2'], 
            params['RelativeInfillOrientation_2'], params['SpatialResolutionmm'], 
            params['WallLineCount'], params['InfillOrientation'], params['RelativeInfillOrientation'],
            nargout=4
        )
        
        matlab_data['point'] = point
        matlab_data['A_true'] = A_true 
        matlab_data['B_true'] = B_true
        matlab_data['C_true'] = C_true
        print("INFO: Slicing completato.")
        return True
        
    except m_engine.MatlabExecutionError as e:
        print(f"ERRORE di esecuzione Matlab nello slicing: {e}")
        return False
    except Exception as e:
        print(f"ERRORE Python/Matlab nello slicing: {e}")
        return False


def extract_gcode_step():
    """Esegue l'estrazione G-code e restituisce la stringa JSON."""
    global matlab_eng, matlab_data
    if matlab_eng is None and not start_matlab_engine():
        return None
    if matlab_data['TR'] is None or matlab_data['point'] is None:
        print("ERRORE: Dati STL o punti di slicing non disponibili.")
        return None
        
    try:
        print("INFO: Avvio dell'estrazione del G-code (JSON)...")
        
        # Chiamata alla funzione Matlab
        json_output_str = matlab_eng.FUNC_extract_gcode(matlab_data['TR'], matlab_data['point'], nargout=1)
        
        print("INFO: Estrazione G-code completata.")
        return json_output_str

    except m_engine.MatlabExecutionError as e:
        print(f"ERRORE di esecuzione Matlab nell'estrazione G-code: {e}")
        return None
    except Exception as e:
        print(f"ERRORE Python/Matlab nell'estrazione G-code: {e}")
        return None


def stop_matlab_engine():
    """Arresta il motore di Matlab."""
    global matlab_eng
    if matlab_eng:
        try:
            print("Chiusura Matlab Engine...")
            matlab_eng.quit()
            matlab_eng = None
            return True
        except Exception as e:
            print(f"Errore durante la chiusura del Matlab Engine: {e}")
            return False
    return True # Già chiuso
