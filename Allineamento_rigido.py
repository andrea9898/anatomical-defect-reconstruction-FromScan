import open3d as o3d
import copy
import numpy as np
import Configs
import trimesh
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
import pyvista as pv
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as colors
from sklearn.cluster import DBSCAN
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


#path_sano = r"C:\Users\andre\OneDrive - University of Pisa\Dottorato\Svizzera\Progetto\Neural Network\Cranio\Sani\Sano1_Caucasian_unif.stl"
#path_malato = r"C:\Users\andre\OneDrive - University of Pisa\Dottorato\Svizzera\Progetto\STL elaborati\Cranio\STL_malati_buoni\Riprodotti\B0002.stl"
#VOXEL_SIZE = 2

def rigid_registration(path_sano, path_malato,path_malato1,final_defect_indices_Allineamento, VOXEL_SIZE = 2, N_Surface_Points=3000, Max_dist=20.0, callback=None):
    
    # callback per barra di avanzamento
    def update_progress(percent):
        if callback:
            callback(percent)
    
    # ALLINEAMENTO E SCALING SENZA MARKER -------------------------------------------------------------------------------------------------------------------------------------
    
    # 1- PREPARAZIONE MESH CON BUCO
    # Creo una nuova mesh senza la regione difettosa
    pv_malato = pv.read(path_malato)
    mesh = pv_malato.copy()
    cells = mesh.faces.reshape(-1, 4)[:, 1:]  # ogni riga: [i, j, k]
    mask_remove = np.zeros(len(cells), dtype=bool)
    defect_set = set(final_defect_indices_Allineamento)
    for i, tri in enumerate(cells):
        if any(v in defect_set for v in tri): # Se almeno un vertice è difettoso → rimuovi triangolo
            mask_remove[i] = True
    cells_to_keep = np.where(~mask_remove)[0] # Inverti per tenere quelli sani
    mesh_with_hole = mesh.extract_cells(cells_to_keep)
    mesh_with_hole = mesh_with_hole.extract_surface()
    mesh_with_hole = mesh_with_hole.clean()
    mesh_with_hole.save(path_malato1)
    update_progress(0.1)
    
    # 2- ESTRAZIONE PC E SUDDIVISIONE IN REGIONI
    # CRANIO: identifico la sottoregione del sano in cui vi è il difetto
    sano_pc, malato_pc = Configs.extraxt_pointcloud(path_sano, path_malato1)
    # CRANIO: suddivido il cranio in 4 sottoporzioni: metà sx, metà dx, metà up e metà down.
    points = np.asarray(sano_pc.points)
    center = np.mean(points, axis=0)
    right_idx = points[:, 0] > center[0]
    sano_right = sano_pc.select_by_index(np.where(right_idx)[0]) #DX
    left_idx = points[:, 0] <= center[0]
    sano_left = sano_pc.select_by_index(np.where(left_idx)[0]) #SX
    top_idx = points[:, 2] > center[2]
    sano_top = sano_pc.select_by_index(np.where(top_idx)[0]) #TOP
    bottom_idx = points[:, 2] <= center[2]
    sano_bottom = sano_pc.select_by_index(np.where(bottom_idx)[0]) #BOTTOM
    regioni = [sano_right, sano_left, sano_top, sano_bottom]
    update_progress(0.2)

    # 3- ALLINEAMENTO GROSSOLANO DELLE SOTTOREGIONI
    # CRANIO: valuto il primo allineamento grossolano per ognuna delle 4 sezioni e prendo la migliore
    best_result = None
    best_score = -np.inf
    for idx, regione in enumerate(regioni):
        sano_fpfh, malato_fpfh = Configs.extraxt_features(regione, malato_pc, VOXEL_SIZE)
        result_ransac = Configs.execute_global_registration(malato_pc,regione,malato_fpfh,sano_fpfh,VOXEL_SIZE)
        result_icp = o3d.pipelines.registration.registration_icp(
            malato_pc,regione,VOXEL_SIZE,result_ransac.transformation,
            o3d.pipelines.registration.TransformationEstimationPointToPoint())
        score = result_icp.fitness
        print(f"Regione {idx} | Fitness: {score:.4f}")
        if score > best_score:
            best_score = score
            best_result = result_icp
            best_index = idx
    result_icp_zero = np.linalg.inv(best_result.transformation)
    regione_best = copy.deepcopy(regioni[best_index]).transform(result_icp_zero)
    sano_aligned_init = copy.deepcopy(sano_pc).transform(result_icp_zero)

    # CRANIO: ritagliamo il cranio sano usando il bounding box del malato - RIPETO CROPPING DI NUOVO DOPO L'ULTIMA TRASFORMAZIONE
    bounds = pv_malato.bounds
    margin = 10.0 
    clip_bounds = [bounds[0]-margin, bounds[1]+margin, 
                   bounds[2]-margin, bounds[3]+margin, 
                   bounds[4]-margin, bounds[5]+margin]
    punti = np.asarray(regione_best.points)
    mask = (
        (punti[:, 0] >= clip_bounds[0]) & (punti[:, 0] <= clip_bounds[1]) &  # X
        (punti[:, 1] >= clip_bounds[2]) & (punti[:, 1] <= clip_bounds[3]) &  # Y
        (punti[:, 2] >= clip_bounds[4]) & (punti[:, 2] <= clip_bounds[5]) )  # Z
    punti_ritagliati = punti[mask]
    regione_best_clipped = o3d.geometry.PointCloud()
    regione_best_clipped.points = o3d.utility.Vector3dVector(punti_ritagliati)
    update_progress(0.4)

    # 4- RIPETO ALLINEAMENTO PER EVITARE ERRORI ISOLATI (PRENDO IL MIGLIORE)
    # Primo allineamento grossolano per ritagliare il modello sano
    sano_fpfh, malato_fpfh = Configs.extraxt_features(regione_best_clipped, malato_pc, VOXEL_SIZE)
    best_result = None
    best_score = -np.inf
    for i in range(10):
        result_ransac = Configs.execute_global_registration(malato_pc,regione_best_clipped,malato_fpfh,sano_fpfh,VOXEL_SIZE)
        result_icp = o3d.pipelines.registration.registration_icp(
            malato_pc,regione_best_clipped,VOXEL_SIZE,result_ransac.transformation,
            o3d.pipelines.registration.TransformationEstimationPointToPlane())
        score = result_icp.fitness
        update_progress(0.4 + 0.2 * (i + 1) / 10)
        print(f"Trial: {i+1} | Fitness: {result_icp.fitness:.4f}")
        if score > best_score:
            best_score = score
            best_result = result_icp
    result_icp_init = best_result.transformation
    sano_aligned_init = copy.deepcopy(regione_best_clipped).transform(result_icp_init)

    # 5- RICERCA DELLO SCALING
    # A partire da questo primo allineamento, vado a ricalcolare le trasformazioni inserendo lo scaling
    center=sano_aligned_init.get_center()
    scales_to_test = np.linspace(0.85, 1.15, 5)
    max_fit = -np.inf
    for i, s in enumerate(scales_to_test):
        # 1. Preparazione
        sano = copy.deepcopy(sano_aligned_init)
        sano.scale(s, center)
        sano_fpfh, malato_fpfh = Configs.extraxt_features(sano, malato_pc, VOXEL_SIZE)
        # 2. Registrazione Globale (RANSAC)
        result_ransac = Configs.execute_global_registration(malato_pc, sano, malato_fpfh, sano_fpfh, VOXEL_SIZE)
        # 3. Rifinitura Locale (ICP Point-to-Plane)
        result_icp = o3d.pipelines.registration.registration_icp(malato_pc, sano, VOXEL_SIZE, result_ransac.transformation,o3d.pipelines.registration.TransformationEstimationPointToPlane())
        current_fit = result_icp.fitness
        dist_std, rmse_std = Configs.get_alignment_error(malato_pc, sano, result_icp.transformation)
        step_prog = 0.6 + ((i + 1) / len(scales_to_test)) * 0.3
        update_progress(step_prog)
        if current_fit > max_fit:
            max_fit = current_fit
            best_results = result_icp
            best_scale = s
            best_transformation = np.linalg.inv(result_icp.transformation)
            print(f"Scale: {s:.3f} | Fitness: {result_icp.fitness:.4f} | New best scale: {best_scale:.3f}")
        else:
            print(f"Scale: {s:.3f} | Fitness: {result_icp.fitness:.4f}")

    # Applicao le trasformazioni
    mesh_sano = o3d.io.read_triangle_mesh(path_sano)
    mesh_sano.transform(result_icp_zero)
    mesh_sano.transform(result_icp_init)
    mesh_sano.scale(best_scale, center)
    mesh_sano.transform(best_transformation)
    pv_sano_fin_PC = Configs.o3d_to_pyvista(mesh_sano)

    pv_sano = pv_sano_fin_PC
    mesh_malato = Configs.pyvista_to_trimesh(pv_malato)
    mesh_sano = Configs.pyvista_to_trimesh(pv_sano)

    # 6- RIFINITURA CON ICP RIGIDO
    # Perfezionamento allineamento rigido con rigid ICP 
    # Ritagliamo il femore sano usando il bounding box del malato - RIPETO CROPPING DI NUOVO DOPO L'ULTIMA TRASFORMAZIONE
    bounds = pv_malato.bounds
    margin = 10.0 
    clip_bounds = [bounds[0]-margin, bounds[1]+margin, 
                   bounds[2]-margin, bounds[3]+margin, 
                   bounds[4]-margin, bounds[5]+margin]
    clipped_sano_ug = pv_sano.clip_box(clip_bounds, invert=False)
    clipped_sano = clipped_sano_ug.extract_surface()
    pv_sano_pulito = clipped_sano.connectivity(extraction_mode='largest')
    pv_sano = pv_sano_pulito
    mesh_sano = Configs.pyvista_to_trimesh(pv_sano)

    # Automatic dense landmark selection and neightbros
    Q_surface, _ = trimesh.sample.sample_surface(mesh_malato,N_Surface_Points)
    proximity = trimesh.proximity.ProximityQuery(mesh_sano)
    P_surface, distances, _ = proximity.on_surface(Q_surface)
    mask_dist = distances < Max_dist
    P_dense = P_surface[mask_dist]
    Q_dense = Q_surface[mask_dist]

    # applico ICP rigida
    matrix, _, _ = trimesh.registration.icp(
        P_dense,
        Q_dense,
        scale=True)
    mesh_sano.apply_transform(matrix)
    pv_sano = Configs.create_pv_mesh(mesh_sano)
    update_progress(0.99)

    return pv_sano, pv_malato

#pv_sano, pv_malato = rigid_registration(path_sano, path_malato, VOXEL_SIZE)
#plotter = pv.Plotter()
#plotter.add_text("Allineamento rigido", font_size=12)
#plotter.add_mesh(pv_malato, color="red", opacity=0.5)
#plotter.add_mesh(pv_sano, color="blue", opacity=0.5)
#plotter.add_axes()
#plotter.show_grid()
#plotter.show()

