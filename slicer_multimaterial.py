import matlab_slicer
import json
import tempfile
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import matplotlib.pyplot as plt
import pyvista as pv
import os
import Configs
from scipy.spatial import cKDTree

def extract_open_shell(volume, cell_indices, offset_surface):
    #Estrae le i sottovolumi aperti
    sub = volume.extract_cells(cell_indices).extract_surface().clean().triangulate()
    # Rimuovi i triangoli che stanno sul piano di taglio
    tree_off = cKDTree(offset_surface.points)
    dists, _ = tree_off.query(sub.points)
    faces = sub.faces.reshape(-1, 4)[:, 1:]
    # Una faccia è sul piano di taglio se tutti i suoi vertici sono vicini all'offset
    on_cut = (dists[faces] < 0.5).all(axis=1)
    keep = np.where(~on_cut)[0]
    shell = sub.extract_cells(keep).extract_surface().clean().triangulate()
    return shell

def union_shell_and_cap(shell, cap, flip):
    edge_shell = shell.extract_feature_edges(boundary_edges=True,feature_edges=False,manifold_edges=False,non_manifold_edges=False)
    edge_cap = cap.extract_feature_edges(boundary_edges=True,feature_edges=False,manifold_edges=False,non_manifold_edges=False)
    parete_laterale = Configs.stitch_boundaries_proportional_multimaterial(edge_shell, edge_cap, flip)
    subvol = (shell.merge(cap).merge(parete_laterale)).clean(tolerance=1e-5).triangulate()
    return subvol, parete_laterale

def smooth_volume_reconstructed(vol, parete):
    original_points = vol.points.copy()
    subvol_smooth_mat = vol.smooth(n_iter=50, relaxation_factor=0.1)
    tree = cKDTree(parete.points)
    distances, _ = tree.query(vol.points)
    weights = np.clip(1.0 - (distances / 2.0), 0, 1)
    displacemets = (subvol_smooth_mat.points - original_points) * weights[:, np.newaxis]
    final_points = original_points + displacemets
    subvol_smooth_mat.points = final_points
    return subvol_smooth_mat

def split_volume(volume, patch, offset_surface, spessore_mat1_mm):
    # Classifica ogni punto del volume per distanza dal offset_surface e dal patch, usando il segno per capire da che parte si trovano
    all_pts = volume.points
    dists_from_inner, _  = cKDTree(patch.points).query(all_pts)
    mask_mat1 = dists_from_inner < spessore_mat1_mm
    # Prendo i triangoli in cui la MAGGIORANZA dei vertici appartiene a Mat.1
    faces = volume.faces.reshape(-1, 4)[:, 1:]   # Nx3 indici vertici
    cell_mat = mask_mat1[faces].mean(axis=1)               # frazione vertici Mat.1 per cella
    idx_mat1 = np.where(cell_mat >= 0.5)[0]
    idx_mat2 = np.where(cell_mat <  0.5)[0]
    shell_mat1 = extract_open_shell(volume, idx_mat1, offset_surface).fill_holes(hole_size=15.0)
    shell_mat2 = extract_open_shell(volume, idx_mat2, offset_surface).fill_holes(hole_size=15.0)
    cap_mat1 = offset_surface.copy()
    cap_mat1.flip_normals()
    flip1=True
    cap_mat2 = offset_surface.copy()
    flip2=True
    # Cucio guscio e superificie di taglio creando parete laterale
    subvol_mat1, parete_laterale1 = union_shell_and_cap(shell_mat1,cap_mat1,flip1)
    subvol_mat2, parete_laterale2 = union_shell_and_cap(shell_mat2,cap_mat2,flip2)
    # Smoothing nella zona limitrofa a quella ricostruita
    subvol_smooth_mat1 = smooth_volume_reconstructed(subvol_mat1, parete_laterale1)
    subvol_smooth_mat2 = smooth_volume_reconstructed(subvol_mat2, parete_laterale2)
    return subvol_smooth_mat1, subvol_smooth_mat2

def set_equal_aspect(ax, all_data):
    combined_data = np.concatenate(all_data, axis=0)
    combined_data = combined_data[np.isfinite(combined_data).all(axis=1)]
    if combined_data.size > 0:
        max_range = np.array([combined_data[:, 0].max() - combined_data[:, 0].min(),
                              combined_data[:, 1].max() - combined_data[:, 1].min(),
                              combined_data[:, 2].max() - combined_data[:, 2].min()]).max() / 2.0
        mid_x = (combined_data[:, 0].max() + combined_data[:, 0].min()) * 0.5
        mid_y = (combined_data[:, 1].max() + combined_data[:, 1].min()) * 0.5
        mid_z = (combined_data[:, 2].max() + combined_data[:, 2].min()) * 0.5
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)

def slide(path, slicing_params):
    ok = matlab_slicer.load_stl_step(path)
    ok = matlab_slicer.run_slicing_step(**slicing_params) # Slicing
    # Recupero traiettorie (nel sistema ruotato)
    A_rot = np.array(matlab_slicer.matlab_data.get('A_true'))
    B_rot = np.array(matlab_slicer.matlab_data.get('B_true'))
    C_rot = np.array(matlab_slicer.matlab_data.get('C_true'))
    return A_rot, B_rot, C_rot

def extract_gcode():
    json = matlab_slicer.extract_gcode_step()
    return json

#script_dir = os.path.dirname(os.path.abspath(__file__))
#path = os.path.join(script_dir, "tmp_stl_0091.stl")
#volume_smoothed = pv.read(path) #volume_smoothed
#path_patch = r"C:\Users\andre\OneDrive - University of Pisa\Dottorato\Svizzera\Progetto\CODES_cranio\Code_v12_Multimaterial\patch_sano.stl"
#patch_sano = pv.read(path_patch) #è il patch della superficie esterna
#mean_normal =[]

def oriented_slicing(volume_smoothed, patch_sano, mean_normal, multi = False):
    # Orientazione prima dello slicing
    z_axis = np.array([0.0, 0.0, 1.0])
    v = np.cross(mean_normal, z_axis)           # asse di rotazione
    s = np.linalg.norm(v)                       # sin(theta)
    c = np.dot(mean_normal, z_axis)             # cos(theta)
    if s < 1e-6:
        R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0]) # mean_normal è già parallela a Z (o antiparallela)
    else:
        vx = np.array([[0, -v[2], v[1]], # Formula di Rodrigues (matrice antisimmetrica)
                       [v[2], 0, -v[0]],
                       [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx * ((1 - c) / (s ** 2))
    center_volume = np.array(volume_smoothed.center)

    # Applico la rotazione al volume
    volume_oriented = Configs.apply_rotation(volume_smoothed, R, center_volume)

    # Applico un resempling al volume
    volume_for_slicing = volume_oriented.decimate(target_reduction=0.8)
    volume_for_slicing = volume_for_slicing.clean(tolerance=1e-5)
    print(f"Triangoli originali:  {volume_smoothed.n_cells}, triangoli dopo decim: {volume_for_slicing.n_cells}")


    if multi:
        SPESSORE_MAT1_mm = 1.7
        COLOR_MAT1 = '#D4500A'
        COLOR_MAT2 = '#1AA824'
        LABEL_MAT1 = 'Materiale 1 — strato interno'
        LABEL_MAT2 = 'Materiale 2 — strato esterno'
        slicing_params_inner = {
            'LayerHeightmm':0.2,
            'LineWidthmm':0.4,
            'WallLineCount':1,
            'wallLineCountTop':1,
            'WallLineCountBottom':1,
            'TopLayers':1,
            'BottomLayers':1,
            'InfillDensity_2':80.0,
            'InfillOrientation_2':45.0,
            'RelativeInfillOrientation_2':90.0,
            'InfillDensity':80.0,
            'InfillOrientation':45.0,
            'RelativeInfillOrientation':90.0,
            'InfillOverlap_2':50.0,
            'PlanarOffsetmm':0,
            'NonPlanarOffsetmm':-0.5,
            'SpatialResolutionmm':0.5,}
        slicing_params_outer = {
            'LayerHeightmm':0.2,
            'LineWidthmm':0.4,
            'WallLineCount':1,
            'wallLineCountTop':1,
            'WallLineCountBottom':1,
            'TopLayers':1,
            'BottomLayers':1,
            'InfillDensity_2':20.0,
            'InfillOrientation_2':45.0,
            'RelativeInfillOrientation_2':90.0,
            'InfillDensity':20.0,
            'InfillOrientation':45.0,
            'RelativeInfillOrientation':90.0,
            'InfillOverlap_2':50.0,
            'PlanarOffsetmm':0,
            'NonPlanarOffsetmm':-0.5,
            'SpatialResolutionmm':0.5,}

        patch_sano_with_normals = patch_sano.compute_normals(cell_normals=False, point_normals=True, consistent_normals=True, auto_orient_normals=True)
        pts = patch_sano_with_normals.points.copy()
        normals = np.array(patch_sano_with_normals.point_normals)

        # Spostiamo i vertici nella direzione delle normali, cambiata di segno, di SPESSORE_MAText mm.
        pts_offset = pts - normals * SPESSORE_MAT1_mm
        offset_surface = pv.PolyData(pts_offset, patch_sano_with_normals.faces)
        offset_surface = offset_surface.clean().triangulate()

        # suddivido in due volumi e salvo
        subvol_smooth_mat1, subvol_smooth_mat2 = split_volume(volume_for_slicing, patch_sano, offset_surface, SPESSORE_MAT1_mm)
        script_dir = os.path.dirname(os.path.abspath(__file__))
        path1 = os.path.join(script_dir, "tmp_stl_0091_inner.stl")
        path2 = os.path.join(script_dir, "tmp_stl_0091_outer.stl")
        subvol_smooth_mat1.save(path2)
        subvol_smooth_mat2.save(path1)

        # Slicing
        print("Avvio Matlab Engine...")
        A_rot1, B_rot1, C_rot1 = slide(path1, slicing_params_inner)
        A_rot2, B_rot2, C_rot2 = slide(path2, slicing_params_outer)
        A_orig1 = Configs.back_transform_trajectory(A_rot1, R, center_volume)
        B_orig1 = Configs.back_transform_trajectory(B_rot1, R, center_volume)
        C_orig1 = Configs.back_transform_trajectory(C_rot1, R, center_volume)
        A_orig2 = Configs.back_transform_trajectory(A_rot2, R, center_volume)
        B_orig2 = Configs.back_transform_trajectory(B_rot2, R, center_volume)
        C_orig2 = Configs.back_transform_trajectory(C_rot2, R, center_volume)

        return A_orig1, B_orig1, C_orig1, A_orig2, B_orig2, C_orig2


    else:
        slicing_params = {
            'LayerHeightmm':0.3,
            'LineWidthmm':0.4,
            'WallLineCount':1,
            'wallLineCountTop':1,
            'WallLineCountBottom':1,
            'TopLayers':1,
            'BottomLayers':1,
            'InfillDensity_2':60.0,
            'InfillOrientation_2':45.0,
            'RelativeInfillOrientation_2':90.0,
            'InfillDensity':30.0,
            'InfillOrientation':45.0,
            'RelativeInfillOrientation':90.0,
            'InfillOverlap_2':50.0,
            'PlanarOffsetmm':0,
            'NonPlanarOffsetmm':-0.5,
            'SpatialResolutionmm':0.5,
        }

        # salvo
        script_dir = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(script_dir, "tmp_stl_009.stl")
        volume_for_slicing.save(path)
        print(f"Volume orientato e semplificato salvato in: {path}")

        # Slicing
        print("Avvio Matlab Engine...")
        A_rot, B_rot, C_rot = slide(path, slicing_params)
        A_orig = Configs.back_transform_trajectory(A_rot, R, center_volume)
        B_orig = Configs.back_transform_trajectory(B_rot, R, center_volume)
        C_orig = Configs.back_transform_trajectory(C_rot, R, center_volume)

        return A_orig, B_orig, C_orig

