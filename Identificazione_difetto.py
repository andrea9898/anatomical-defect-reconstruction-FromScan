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
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

#path_malato = r"C:\Users\andre\OneDrive - University of Pisa\Dottorato\Svizzera\Progetto\STL elaborati\Cranio\STL_malati_buoni\Riprodotti\B0002.stl"
#pv_malato = pv.read(path_malato)
#
##rete
#PATH_RETE = r"C:\Users\andre\OneDrive - University of Pisa\Dottorato\Svizzera\Progetto\Neural Network\Pointnet_Pointnet2_pytorch"
#PATH_CHECKPOINT = os.path.join(PATH_RETE, 'log', 'part_seg', 'cranium_26_03_CurvatureABS_PCA_batch10_rotZ_rot20deg_8kPoints', 'checkpoints', 'best_model.pth')
#if PATH_RETE not in sys.path:
#    sys.path.append(PATH_RETE)
#    sys.path.append(os.path.join(PATH_RETE, 'models'))
#MODEL = importlib.import_module('pointnet2_part_seg_msg_Curvature')

# Identificazione difetto tramite PointNet++
def identify_defect_with_pointnet(pv_malato, PATH_CHECKPOINT, MODEL,erode_step=1):
    # 1. Preparazione Dati per la Rete
    pv_malato = pv_malato.compute_normals(cell_normals=False, point_normals=True, consistent_normals=True)
    print("Identificazione difetto con IA in corso...")
    num_points_input = 8192 # Lo stesso del training
    points_full = np.asarray(pv_malato.points)
    normals_full = np.asarray(pv_malato.point_normals)
    idx = Configs.farthest_point_sampling(points_full, num_points_input)
    points_sampled_ORIGINAL = points_full[idx].copy() #li salvo non normalizzati
    points_sampled = points_full[idx].copy()
    normals_sampled = normals_full[idx].copy()
    # 2. Normalizzazione (la rete è stata addestrata su dati normalizzati)
    centroid = np.mean(points_sampled, axis=0)
    points_sampled -= centroid
    dist = np.max(np.sqrt(np.sum(points_sampled ** 2, axis=1)))
    points_sampled /= dist
    # NEW STEP - calcolo PCA e rioriento
    points_final, normals_final = Configs.apply_pca_alignment(points_sampled, normals_sampled)
    normals_final = normals_final / np.linalg.norm(normals_final, axis=1, keepdims=True)
    # NEW STEP - calcolo la curvatura
    curv = Configs.compute_curvature_offline(points_final)
    curvature = np.abs(curv)
    # 3. unisco punti e normali
    input_data = np.concatenate([points_final, normals_final, curvature], axis=1)
    input_tensor = torch.from_numpy(input_data).float().unsqueeze(0).transpose(2, 1).cuda() 
    # 4. Caricamento Modello e Predizione
    classifier = MODEL.get_model(num_classes=2, normal_channel=True).cuda()
    checkpoint = torch.load(PATH_CHECKPOINT)
    classifier.load_state_dict(checkpoint['model_state_dict'])
    classifier.eval()
    with torch.no_grad():
        cls_label = torch.zeros((1,1)).to(input_tensor.device)
        seg_pred, _ = classifier(input_tensor, cls_label)
        pred_choice = seg_pred.cpu().data.numpy()
        pred_choice = np.argmax(pred_choice, 2)[0] # Array di 0 e 1 (4096 punti)

    # POST PROCESSING: Inflate ---> Close Holes --> Erode
    # 5. Inflate
    tree = cKDTree(points_final)
    _, idxs = tree.query(points_final, k=12) # Inflate
    pred_dilated = np.any(pred_choice[idxs] == 1, axis=1).astype(int)
    # 6. filtraggio per rimozione buchi
    sani_idx = np.where(pred_dilated == 0)[0]
    points_sani = points_final[sani_idx]
    if len(sani_idx) > 0:
        # Raggruppo i punti sani in isole 
        clustering = DBSCAN(eps=0.05, min_samples=8).fit(points_sani)
        labels_cluster = clustering.labels_
    # Cerco largest island
    unique_labels, counts = np.unique(labels_cluster, return_counts=True)
    mask_noise = unique_labels != -1 # devo escludiamo il rumore di DBSCAN (label -1)
    if np.any(mask_noise):
        id_continente_sano = unique_labels[mask_noise][np.argmax(counts[mask_noise])]
        # Identifico le isole minori
        buchi_nel_difetto_mask = labels_cluster != id_continente_sano
        # Estraggo gli indici originari di quei punti
        idx_da_convertire = sani_idx[buchi_nel_difetto_mask]
        # Aggiorno le predizioni
        pred_choice_closed = pred_dilated.copy()
        pred_choice_closed[idx_da_convertire] = 1
    # 7. Erode
    pred_current = pred_choice_closed.copy()
    tree = cKDTree(points_final)
    _, idxs2 = tree.query(points_final, k=12)
    pred_current  = np.all(pred_current[idxs2] == 1, axis=1).astype(int)
    pred_Allineamento = pred_current 
    if erode_step > 1:
        for i in range(erode_step-1):
            pred_current  = np.all(pred_current[idxs2] == 1, axis=1).astype(int)
    pred_final = pred_current 

    # 8. Mapping dei risultati sulla mesh originale
    tree_sampled = cKDTree(points_sampled_ORIGINAL) # Riportiamo in scala originale
    _, nearest_idx = tree_sampled.query(points_full)
    full_pred = pred_final[nearest_idx]
    full_pred_Allineamento = pred_Allineamento[nearest_idx]
    final_defect_indices = np.where(full_pred == 1)[0]
    final_defect_indices_Allineamento = np.where(full_pred_Allineamento == 1)[0]
    Q_defect_auto = points_full[final_defect_indices]

    return Q_defect_auto, pred_final, points_sampled_ORIGINAL, final_defect_indices_Allineamento


#Q_defect_auto, pred_final, points_sampled_ORIGINAL = identify_defect_with_pointnet(pv_malato, PATH_CHECKPOINT, MODEL)
## Visualizzazione
#point_cloud = pv.PolyData(points_sampled_ORIGINAL) 
#point_cloud["Labels"] = pred_final # Aggiungiamo i label 0/1
#p_check = pv.Plotter()
#p_check.add_text("Output Rete", font_size=10)
#p_check.add_mesh(point_cloud, scalars="Labels", cmap="viridis", point_size=5, render_points_as_spheres=True)
#p_check.show()



