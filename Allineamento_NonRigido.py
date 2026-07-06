import open3d as o3d
import copy
import numpy as np
import Configs
import trimesh
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
import os
import sys
import pyvista as pv
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as colors
import torch
import importlib
from sklearn.cluster import DBSCAN
import matlab_slicer
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def TPS_Deformation(mesh_sano, mesh_malato, Q_defect_auto, Q_surface, smoothing, Max_dist=20.0):
    
    # Aggiorno le corrispondenze e calcolo maschera distanza per le corrispondenze
    proximity = trimesh.proximity.ProximityQuery(mesh_sano)                                                                                    
    P_surface, distances, _ = proximity.on_surface(Q_surface)                                                                                  
    mask_dist = distances < Max_dist

    # calcolo maschera basata sulle normali
    tree_vertices_mal = cKDTree(mesh_malato.vertices) # Normali sui punti corrispondenti sul malato
    _, idx_mal = tree_vertices_mal.query(Q_surface)
    normals_Q = mesh_malato.vertex_normals[idx_mal]
    tree_vertices_sano = cKDTree(mesh_sano.vertices) # Normali sui punti corrispondenti sul sano
    _, idx_sano = tree_vertices_sano.query(P_surface)
    normals_P = mesh_sano.vertex_normals[idx_sano]
    dot = np.einsum('ij,ij->i', normals_P, normals_Q)
    mask_normal = dot > 0.7 

    # Aggiorno le corrispondenze da NON considerare nella regione di osso malato in cui vi è il difetto                                        
    tree_defect = cKDTree(Q_defect_auto)                                                                                                       
    dist_defect, _ = tree_defect.query(Q_surface)                                                                                              
    mask_defect = dist_defect > 2                                                                                                              

    # Aggiorno maschera finale for coarse TPS                                                                                                  
    mask_final = mask_dist & mask_normal & mask_defect                                                                                         
    P_dense = P_surface[mask_final]                                                                                                            
    Q_dense = Q_surface[mask_final]                                                                                                            

    # Compute the Thin Plate Spline deformation using RBFInterpolator                                                                          
    tps = RBFInterpolator(                                                                                                                     
        P_dense,                                                                                                                               
        Q_dense,                                                                                                                               
        kernel='thin_plate_spline',                                                                                                            
        smoothing=smoothing)                                                                                                            
    V = mesh_sano.vertices                                                                                                                     
    V_deformed = tps(V)  
    return V,V_deformed                                                                                                                      


def non_rigid_registration(pv_sano, pv_malato, Q_defect_auto, N_Surface_Points=5000, callback=None):
    
    # callback per barra di avanzamento
    def update_progress(percent):
        if callback:
            callback(percent)
    
    # 1- PREPARAZIONE DEI DATI
    # -------------------- Ritaglio il sano in un intorno del difetto ------------------------
    xmin, ymin, zmin = Q_defect_auto.min(axis=0)
    xmax, ymax, zmax = Q_defect_auto.max(axis=0)
    offset = 10.0 
    bounds = [xmin - offset, xmax + offset,
              ymin - offset, ymax + offset,
              zmin - offset, zmax + offset]
    sano_ridotto = pv_sano.clip_box(bounds, invert=False).extract_surface()
    pv_sano_ridotto = sano_ridotto.connectivity(extraction_mode='largest')
    pv_sano = pv_sano_ridotto
    mesh_sano = Configs.pyvista_to_trimesh(pv_sano)
    pv_malato = pv_malato.clip_box(bounds, invert=False).extract_surface()
    mesh_malato = Configs.pyvista_to_trimesh(pv_malato)
    update_progress(0.1)

    # 2- PASSAGGIO COARSE
    # -------------------- Allineamento non rigido grossolano con una TPS leggera ------------------------
    D_max = 30.0 
    tree_mal = cKDTree(mesh_malato.vertices)  
    n_vert = len(mesh_malato.vertices)
    if n_vert < N_Surface_Points and n_vert >3000:
        Q_surface = mesh_malato.vertices    
    else:    
        Q_surface, _ = trimesh.sample.sample_surface(mesh_malato,N_Surface_Points)
    print(f"Campioni sulla mesh = {len(Q_surface)}")  
    mesh_sano.vertex_normals
    mesh_malato.vertex_normals       

    smoothing_coarse = 10

    # Aggiorno le corrispondenze, calcolo maschera e calcolo TPS
    V, V_deformed = TPS_Deformation(mesh_sano, mesh_malato, Q_defect_auto, Q_surface, smoothing_coarse)

    # Aggiornamento/calcolo dei pesi per DISTANZA (peso maggiore alla regione di osso sano più vicina alla regione scansionata)          
    dist_to_mal, _ = tree_mal.query(mesh_sano.vertices)                                                                                          
    weights = np.clip(1.0-dist_to_mal/D_max, 0.0, 1.0)

    # Blending finale                                                                                                                            
    weights_total = weights                                                                                                
    V_final = V + weights_total[:, None] * (V_deformed - V)                                                                              

    # Create the deformed mesh                                                                                                                   
    mesh_sano.vertices = V_final  
    pv_sano = Configs.create_pv_mesh(mesh_sano)
    update_progress(0.6)

    # 3- PASSAGGIO FINE
    # -------------------- Allineamento non rigido fine con una TPS più spinta ---------------------------
    smoothing_fine = 1e-3
    n_iter = 1

    # TPS iterativo aggiornando corrispondenze e pesi
    for it in range(n_iter):                         
        print(f"Iterazione coarse {it+1}/{n_iter}")      

        # Aggiorno le corrispondenze, calcolo maschera e calcolo TPS
        V, V_deformed = TPS_Deformation(mesh_sano, mesh_malato, Q_defect_auto,Q_surface, smoothing_fine)

        # Aggiornamento/calcolo dei pesi per DISTANZA e per DIFETTO (peso maggiore alla regione di osso sano più vicina alla regione scansionata e peso nullo alla regione del difetto) 
        dist_to_mal, _ = tree_mal.query(mesh_sano.vertices)
        weights = np.clip(1.0-dist_to_mal/D_max, 0.0, 1.0)

        # Aggiorno i pesi nella zona del DIFETTO
        tree_mal = cKDTree(mesh_malato.vertices)                                                                          
        _, idx_mal = tree_mal.query(Q_defect_auto)
        normals_def = mesh_malato.vertex_normals[idx_mal]
        mean_normal = np.mean(normals_def, axis=0)
        mean_normal /= np.linalg.norm(mean_normal)
        push_distance = 20.0  # mm, pprto avanti la mesh sana, così sono sicuro che è tutta esterna rispetto alla mesh malata e posso proiettare
        mesh_sano.vertices += mean_normal * push_distance
        ray_origins = Q_defect_auto
        ray_directions = np.tile(mean_normal, (len(ray_origins),1))
        loc, idx_ray, _ = mesh_sano.ray.intersects_location(ray_origins=ray_origins,ray_directions=ray_directions)
        projected_points = []
        max_projection_distance = 150.0  #AL MOMENTO NON HA SENSO PERCHE' HO TRASALTO LA MESH
        for i, origin in enumerate(ray_origins):
            mask = idx_ray == i
            if np.any(mask):
                pts = loc[mask]
                dists = np.linalg.norm(pts - origin, axis=1)
                best_idx = np.argmin(dists)
                if dists[best_idx] < max_projection_distance:
                    projected_points.append(pts[best_idx])
        projected_points = np.array(projected_points)
        mesh_sano.vertices -= mean_normal * push_distance
        projected_points -= mean_normal * push_distance
        tree_proj = cKDTree(projected_points)
        dist_to_proj, _ = tree_proj.query(mesh_sano.vertices)
        inner_radius = 2.0
        outer_radius = 6.0
        t = (dist_to_proj - inner_radius) / (outer_radius - inner_radius)
        t = np.clip(t, 0.0, 1.0)
        weights_defect = 3*t**2 - 2*t**3

        # Blending finale
        weights_total = weights * weights_defect
        V_final = V + weights_total[:, None] * (V_deformed - V)
        mesh_sano.vertices = V_final
        update_progress(0.99)

    pv_sano = Configs.create_pv_mesh(mesh_sano)
    return pv_sano, mesh_sano, weights_defect, mean_normal

#pv_sano, mesh_sano, weights_defect, mean_normal = non_rigid_registration(pv_sano, pv_malato, Q_defect_auto, N_Surface_Points)
#
## VISUALIZZAZIONE ----------------------------------------------------------------------------------
#plotter = pv.Plotter()
#plotter.add_mesh(pv_malato, color="red", opacity=0.5)
#plotter.add_mesh(pv_sano, color="blue", opacity=0.5)
#plotter.add_key_event("s", lambda: Configs.save_stl(mesh_sano,"mesh_coarse_registered"))
#plotter.add_axes()
#plotter.show_grid()
#plotter.reset_camera()
#plotter.show()

