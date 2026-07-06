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


def extract_patch(vol1,vol2,tol):
    #estrae patch di vol1 sulla base della distanza da vol2
    dist_mesh = vol1.compute_implicit_distance(vol2)
    mask = np.abs(dist_mesh["implicit_distance"]) > tol
    patch = vol1.extract_points(mask).extract_surface()
    patch = Configs.clean_patch(patch)
    if patch.n_points == 0:
        print("WARNING: patch vuota")
    return patch

def union_shell_and_cap(shell, cap, flip):
    edge_shell = shell.extract_feature_edges(boundary_edges=True,feature_edges=False,manifold_edges=False,non_manifold_edges=False)
    edge_cap = cap.extract_feature_edges(boundary_edges=True,feature_edges=False,manifold_edges=False,non_manifold_edges=False)
    parete_laterale = Configs.stitch_boundaries_proportional_multimaterial(edge_shell, edge_cap, flip)
    subvol = (shell.merge(cap).merge(parete_laterale)).clean(tolerance=1e-5).triangulate()
    return subvol, parete_laterale

def smooth_volume_reconstructed(vol, parete):
    original_points = vol.points.copy()
    volume_smoothed = vol.smooth(n_iter=50, relaxation_factor=0.1)
    tree = cKDTree(parete.points)
    distances, _ = tree.query(vol.points)
    weights = np.clip(1.0 - (distances / 2.0), 0, 1)
    displacemets = (volume_smoothed.points - original_points) * weights[:, np.newaxis]
    final_points = original_points + displacemets
    volume_smoothed.points = final_points
    volume_smoothed = volume_smoothed.fill_holes(hole_size=1000.0)
    return volume_smoothed


#path_sano = r"C:\Users\andre\OneDrive - University of Pisa\Dottorato\Svizzera\Progetto\Neural Network\Cranio\Sani\Sano1_Caucasian_unif.stl"
#path_malato = r"C:\Users\andre\OneDrive - University of Pisa\Dottorato\Svizzera\Progetto\STL elaborati\Cranio\STL_malati_buoni\Riprodotti\B0002.stl"
#pv_malato = pv.read(path_malato)
#pv_sano = pv.read(path_sano)
#Q_defect_auto = []


def extract_volume(pv_sano, pv_malato, Q_defect_auto):

    # -------------------- Volume extraction ------------------------------------------------------------
    # Ritaglio sano e malato in un intorno del difetto usando i punti selezionati manualmente prima
    centro_difetto = np.mean(Q_defect_auto, axis=0)
    if len(Q_defect_auto) > 1:
        distanze_coppie = pdist(Q_defect_auto)
        raggio_ritaglio = float(np.max(distanze_coppie)/2)*1.1
    else:
        raggio_ritaglio = 20
    dist_sano = np.linalg.norm(pv_sano.points - centro_difetto, axis=1)
    dist_malato = np.linalg.norm(pv_malato.points - centro_difetto, axis=1)
    sano_cropped = pv_sano.extract_points(dist_sano < raggio_ritaglio).extract_surface()
    malato_cropped = pv_malato.copy()
    malato_cropped = malato_cropped.extract_points(dist_malato < raggio_ritaglio).extract_surface()

    tol = 0.8 # 1.5 mm, tolleranza della registrazione -----> IN UNA GUI RENDERE QUESTO PARAMETRO INTERATTIVO RISOLVEREBBE MOLTI PROBLEMI <----- ------------------------------------- AGIRE QUI

    # Estraggo la superficie del difetto dal sano (top layer) e dal malato (bottom)
    patch_sano = extract_patch(sano_cropped,malato_cropped,tol)
    patch_malato = extract_patch(malato_cropped,sano_cropped,tol)
    if patch_sano is None or patch_malato is None:
        raise ValueError("Patch vuote: controlla tol o registrazione")
    # Genero parete laterale, combino e chiudo il volume
    volume_solid, parete_laterale = union_shell_and_cap(patch_sano,patch_malato,flip=False)
    volume_smoothed = smooth_volume_reconstructed(volume_solid, parete_laterale)

    edges = volume_smoothed.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False)
    if edges.n_points == 0:
        print("Successo: Il volume è Manifold")
    else:
        print(f"Attenzione: Ci sono {edges.n_points} punti che formano bordi aperti.")
    
    return volume_smoothed, patch_sano

#volume_smoothed = extract_volume(pv_sano, pv_malato, Q_defect_auto)
#
## VISUALIZZAZIONE ----------------------------------------------------------------------------------
#pv_malato_full = pv.read(path_malato)
#plotter = pv.Plotter()
#plotter.add_mesh(pv_malato_full, color="red", opacity=1)
#plotter.add_mesh(volume_smoothed, color="green", opacity=1)
#plotter.add_axes()
#plotter.show_grid()
#plotter.reset_camera()
#plotter.show()