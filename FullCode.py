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

# Step algoritmo
from Allineamento_rigido import rigid_registration
from Identificazione_difetto import identify_defect_with_pointnet
import Allineamento_NonRigido
import Estrazione_volume
import slicer_multimaterial

# STL di partenza
path_sano = r"C:\Users\andre\OneDrive - University of Pisa\Dottorato\Svizzera\Progetto\Neural Network\Cranio\Sani\Sano1_Caucasian_unif.stl"
path = r"C:\Users\andre\OneDrive - University of Pisa\Dottorato\Svizzera\Progetto\STL elaborati\Cranio\STL_malati_buoni\Riprodotti"
path_malato = os.path.join(path, "B00091.stl")

# PointNet++
PATH_RETE = r"C:\Users\andre\OneDrive - University of Pisa\Dottorato\Svizzera\Progetto\Neural Network\Pointnet_Pointnet2_pytorch"
PATH_CHECKPOINT = os.path.join(PATH_RETE, 'log', 'part_seg', 'cranium_26_03_CurvatureABS_PCA_batch10_rotZ_rot20deg_8kPoints', 'checkpoints', 'best_model.pth')
if PATH_RETE not in sys.path:
    sys.path.append(PATH_RETE)
    sys.path.append(os.path.join(PATH_RETE, 'models'))
MODEL = importlib.import_module('pointnet2_part_seg_msg_Curvature')
# Identificazione difetto tramite PointNet++
pv_malato = pv.read(path_malato)
erode_step=1
Q_defect_auto, pred_final, points_sampled_ORIGINAL, final_defect_indices_Allineamento = identify_defect_with_pointnet(pv_malato, PATH_CHECKPOINT, MODEL,erode_step)
point_cloud = pv.PolyData(points_sampled_ORIGINAL) 
point_cloud["Labels"] = pred_final
p_check = pv.Plotter(shape=(1, 2), window_size=(1200, 600))
p_check.subplot(0, 0)
p_check.add_text("Output Rete", font_size=10)
p_check.add_mesh(point_cloud, scalars="Labels", cmap="viridis", point_size=5, render_points_as_spheres=True)
p_check.subplot(0, 1)
p_check.add_text("Mesh Finale", font_size=10)
p_check.add_mesh(pv_malato, color="lightgray", opacity=0.3)
p_check.add_mesh(pv.PolyData(Q_defect_auto), color="yellow", point_size=3, label="Difetto Mappato")
p_check.show()


# Allineamento rigido
Voxel_size = 2
N_Surface_Points = 3000
Max_dist = 20.0
path_malato1 = os.path.join(path, "Buco.stl")
pv_sano, pv_malato = rigid_registration(path_sano, path_malato, path_malato1, final_defect_indices_Allineamento, Voxel_size, N_Surface_Points, Max_dist)
plotter = pv.Plotter()
plotter.add_text("Allineamento rigido", font_size=12)
plotter.add_mesh(pv_malato, color="red", opacity=0.5)
plotter.add_mesh(pv_sano, color="blue", opacity=0.5)
plotter.add_axes()
plotter.show_grid()
plotter.show()


# Registrazione non rigida con TPS
N_Surface_Points = 5000
pv_sano, mesh_sano, weights_defect, mean_normal = Allineamento_NonRigido.non_rigid_registration(pv_sano, pv_malato, Q_defect_auto, N_Surface_Points)
pv_mesh_sano = copy.deepcopy(pv_sano)
pv_mesh_sano.point_data["Pesi_Difetto"] = weights_defect
plotter = pv.Plotter(shape=(2, 2), window_size=(1600, 700))
plotter.subplot(0, 0)
plotter.add_mesh(pv_mesh_sano, scalars="Pesi_Difetto", cmap="bwr",clim=[0, 1],scalar_bar_args={"title": "Peso Blending"},show_edges=False,opacity=0.7)
plotter.add_mesh(pv_malato, color="green", opacity=0.5)
plotter.subplot(0, 1)
plotter.add_mesh(pv_mesh_sano, scalars="Pesi_Difetto", cmap="bwr",clim=[0, 1],scalar_bar_args={"title": "Peso Blending"},show_edges=False,)
plotter.subplot(1, 0)
plotter.add_mesh(pv_malato, color="red", opacity=0.5)
plotter.add_mesh(pv_sano, color="blue", opacity=0.5)
plotter.subplot(1, 1)
plotter.add_mesh(pv_sano, color="blue", opacity=1)
plotter.add_key_event("s", lambda: pv_sano.save("sano_allineato_nonrigido.stl"))
plotter.link_views()
plotter.reset_camera()
plotter.show()


# Volume extraction
volume_smoothed, patch_sano = Estrazione_volume.extract_volume(pv_sano, pv_malato, Q_defect_auto)
plotter = pv.Plotter()
plotter.add_text("Difetto sovrapposto a scansione", font_size=12)
plotter.add_mesh(pv_malato, color="red", opacity=1)
plotter.add_mesh(volume_smoothed, color="green", opacity=1)
plotter.add_axes()
plotter.show_grid()
plotter.reset_camera()
plotter.show()


# Volume orientation and slicing 
multi = False
if multi:
    A_orig1, B_orig1, C_orig1, A_orig2, B_orig2, C_orig2, COLOR_MAT1, COLOR_MAT2, LABEL_MAT1, LABEL_MAT2 = slicer_multimaterial.oriented_slicing(volume_smoothed, patch_sano, mean_normal, multi)
    all_data = []
    fig = plt.figure(figsize=(24, 24))
    ax = fig.add_subplot(111, projection='3d')
    verts = pv_malato.points
    skip = 1  # prendi 1 punto ogni tot. Per velocizzare plot
    ax.scatter(verts[::skip, 0], verts[::skip, 1], verts[::skip, 2],s=0.5, c="#4657B4", alpha=0.2, depthshade=False)
    ax.plot(C_orig1[:, 0], C_orig1[:, 1], C_orig1[:, 2], color=COLOR_MAT1, linewidth=1.0)
    ax.plot(A_orig1[:, 0], A_orig1[:, 1], A_orig1[:, 2], color=COLOR_MAT1, linewidth=1.0)
    ax.plot(B_orig1[:, 0], B_orig1[:, 1], B_orig1[:, 2], color=COLOR_MAT1, linewidth=1.0)
    all_data.append(C_orig1[:, :3])
    all_data.append(A_orig1[:, :3])
    all_data.append(B_orig1[:, :3])
    ax.plot(C_orig2[:, 0], C_orig2[:, 1], C_orig2[:, 2], color=COLOR_MAT2, linewidth=1.0)
    ax.plot(A_orig2[:, 0], A_orig2[:, 1], A_orig2[:, 2], color=COLOR_MAT2, linewidth=1.0)
    ax.plot(B_orig2[:, 0], B_orig2[:, 1], B_orig2[:, 2], color=COLOR_MAT2, linewidth=1.0)
    all_data.append(C_orig2[:, :3])
    all_data.append(A_orig2[:, :3])
    all_data.append(B_orig2[:, :3])
    # Assi uguali
    if all_data:
        slicer_multimaterial.set_equal_aspect(ax, all_data)
    ax.legend(loc='upper left', fontsize=11, framealpha=0.85)
    ax.grid(False)
    ax.set_axis_off()
    plt.tight_layout()
    plt.show()
else:
    A_orig, B_orig, C_orig = slicer_multimaterial.oriented_slicing(volume_smoothed, patch_sano, mean_normal, multi)
    all_data = []
    fig = plt.figure(figsize=(24, 24))
    ax = fig.add_subplot(111, projection='3d')
    verts = pv_malato.points
    skip = 1  # prendi 1 punto ogni tot. Per velocizzare plot
    ax.scatter(verts[::skip, 0], verts[::skip, 1], verts[::skip, 2],s=0.5, c="#4657B4", alpha=0.2, depthshade=False)
    ax.plot(C_orig[:, 0], C_orig[:, 1], C_orig[:, 2], color=[0, 0.4470, 0.7410], linewidth=1.0)
    ax.plot(A_orig[:, 0], A_orig[:, 1], A_orig[:, 2], color=[0.9290, 0.6940, 0.1250], linewidth=1.0)
    ax.plot(B_orig[:, 0], B_orig[:, 1], B_orig[:, 2], color=[0.8500, 0.3250, 0.0980], linewidth=1.0)
    all_data.append(C_orig[:, :3])
    all_data.append(A_orig[:, :3])
    all_data.append(B_orig[:, :3])
    # Assi uguali
    if all_data:
        slicer_multimaterial.set_equal_aspect(ax, all_data)
    ax.legend(loc='upper left', fontsize=11, framealpha=0.85)
    ax.grid(False)
    ax.set_axis_off()
    plt.tight_layout()
    plt.show()