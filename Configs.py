import open3d as o3d
import copy
import numpy as np
import trimesh
import pyvista as pv
from sklearn.decomposition import PCA
import os
from scipy.interpolate import interp1d
from scipy.spatial import KDTree
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as colors
import torch
import importlib
from sklearn.cluster import DBSCAN

# FUNZIONI PER REGISTRAZIONE RIGIDA E SCALING SENZA MARKER -------------------------
def extraxt_pointcloud(source_path, target_path):
    # Caricamento delle mesh
    source = o3d.io.read_triangle_mesh(source_path) # Il femore SANO
    target = o3d.io.read_triangle_mesh(target_path) # Il femore MALATO (parziale)
    # Conversione in nuvole di punti (necessaria per questi algoritmi)
    source_pc = source.sample_points_poisson_disk(number_of_points=30000)
    target_pc = target.sample_points_poisson_disk(number_of_points=5000)
    return source_pc, target_pc

def extraxt_features(source_pc, target_pc, voxel_size):
    # Calcolo delle normali (fondamentale per Point-to-Plane)
    source_pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
    target_pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
    # Estrazione delle "firme" geometriche (FPFH)
    source_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        source_pc, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5, max_nn=100))
    target_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        target_pc, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5, max_nn=100))
    return source_fpfh, target_fpfh

def execute_global_registration(source, target, source_fpfh, target_fpfh, voxel_size):
    distance_threshold = voxel_size * 1.5
    # RANSAC per l'allineamento iniziale
    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source, target, source_fpfh, target_fpfh, False , distance_threshold,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False), 3,
        [o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
         o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold)],
        o3d.pipelines.registration.RANSACConvergenceCriteria(4000000, 500))
    return result

def get_alignment_error(source_pc, target_pc, transformation):
    """Calcola l'errore medio di distanza dopo la trasformazione."""
    temp_source = copy.deepcopy(source_pc).transform(transformation)
    # Calcola la distanza da ogni punto di source al punto più vicino in target
    dists = temp_source.compute_point_cloud_distance(target_pc)
    dists = np.asarray(dists)
    mean_dist = np.mean(dists)
    rmse = np.sqrt(np.mean(dists**2))
    return mean_dist, rmse

def o3d_to_pyvista(mesh_o3d):
    vertices = np.asarray(mesh_o3d.vertices)
    faces = np.asarray(mesh_o3d.triangles)
    # PyVista vuole: [3, v0, v1, v2, 3, v0, v1, v2, ...]
    faces_pv = np.hstack(
        np.column_stack([np.full(len(faces), 3), faces])
    )
    return pv.PolyData(vertices, faces_pv)

def compute_registration_error_map(source, target, transformation):

    src = copy.deepcopy(source)
    src.transform(transformation)
    distances = np.asarray(src.compute_point_cloud_distance(target))

    # Normalizzazione robusta (evita che pochi outlier saturino tutto)
    vmin = np.percentile(distances, 5)
    vmax = np.percentile(distances, 95)
    norm = colors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    cmap = cm.get_cmap('turbo')  # ottima per errori geometrici

    colors_mapped = cmap(norm(distances))[:, :3]
    src.colors = o3d.utility.Vector3dVector(colors_mapped)
    return src, distances, vmin, vmax, cmap

def show_colorbar(vmin, vmax, cmap):
    fig, ax = plt.subplots(figsize=(5, 1))
    fig.subplots_adjust(bottom=0.5)
    norm = colors.Normalize(vmin=vmin, vmax=vmax)
    cb = plt.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap),
                      cax=ax, orientation='horizontal')

    cb.set_label('Registration error (mm)')
    plt.show()


# FUNZIONI PER SELEZIONE AUTOMATICA DIFETTO -------------------------
def vertex_areas(mesh):
    """ Barycentric dual area per vertice. """
    faces = mesh.faces
    vertices = mesh.vertices
    tri = vertices[faces]
    # area di ogni triangolo
    cross = np.cross(tri[:,1] - tri[:,0], tri[:,2] - tri[:,0])
    face_area = 0.5 * np.linalg.norm(cross, axis=1)
    # distribuisci 1/3 dell'area a ciascun vertice
    A = np.zeros(len(vertices))
    for i in range(3):
        np.add.at(A, faces[:, i], face_area / 3.0)
    return A

def mean_curvature(mesh):
    V = mesh.vertices
    L = trimesh.smoothing.laplacian_calculation(mesh, equal_weight=False)
    A = vertex_areas(mesh)
    HN = L @ V
    H = np.linalg.norm(HN, axis=1) / (2.0 * A)
    return H

def taubin_smooth_scalar(mesh, values, lamb, nu, iterations):
    """Taubin smoothing applicato ad uno scalare su mesh (NON alla geometria!)"""
    L = trimesh.smoothing.laplacian_calculation(mesh, equal_weight=False)
    v = values.copy()
    for _ in range(iterations):
        v = v + lamb * (L @ v)   # forward step
        v = v + nu   * (L @ v)   # backward step (Taubin)
    return v


# FUNZIONI PER REGISTRAZIONE NON RIGIDA -------------------------------------------- CONTROLLARE QUALI USO
# Funzione per creare un oggetto PolyData per visualizzarlo con PyVista
def create_pv_mesh(mesh):
    pv_mesh = pv.PolyData(
        mesh.vertices,
        np.hstack([np.full((len(mesh.faces), 1), 3), mesh.faces]))
    return pv_mesh

# Funzione per passare da PolyData a trimesh
def pyvista_to_trimesh(pv_mesh):
    vertices = pv_mesh.points
    faces = pv_mesh.faces.reshape(-1, 4)[:, 1:]
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

# Funzione per applicare la rototraslazione
def apply_rigid_transform(vertices, R, t):
    return vertices @ R.T + t

# Funzione per applicare la rototraslazione a una mesh PyVista
def apply_rotation(mesh_pv, R_3x3, center):
    """Ruota una mesh PyVista attorno a center."""
    T = np.eye(4)
    T[:3, :3] = R_3x3
    T[:3, 3] = center - R_3x3 @ center
    return mesh_pv.transform(T, inplace=False)

# Funzione per applicare la rototraslazione a nuvola di punti
def rotate_points(pts, R_3x3, center):
    """Ruota un array Nx3 di punti attorno a center."""
    return (R_3x3 @ (pts - center).T).T + center

# Funzione per applicare la rototraslazione INVERSA a nuvola di punti
def rotate_points_back(pts, R_3x3, center):
    """Rotazione inversa (R^T) di un array Nx3 attorno a center."""
    return (R_3x3.T @ (pts - center).T).T + center



# FUNZIONI STEP3 -------------------------------------------------------------------------------------------------------------------------------------------
# Funzione per salvare STL
def save_stl(mesh, name):
    if not name.lower().endswith(".stl"):
        name += ".stl"
    script_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(script_dir, name)
    mesh.export(path)
    print("STL salvato")



# FUNZIONI STEP4 -------------------------------------------------------------------------------------------------------------------------------------------
# Funzione per mantenere l'isola principale
def clean_patch(patch):
    if patch.n_points == 0:
        return patch
    cleaned = patch.connectivity(extraction_mode='largest')
    return cleaned.extract_surface()

def order_points_by_connectivity(edge_mesh):
    """Ordina i punti seguendo la connettività reale delle linee"""
    lines = edge_mesh.lines.reshape(-1, 3)[:, 1:] # l'oggetto polydata relativo ad un perimetro (che ha una dimensione in meno di quello relativo a una superficie)
                                                  # ha due campi:
                                                  # 1) "edge_mesh.points" che è una matrice N*3;
                                                  # 2) e "edge_mesh.lines" che è un vettore monodimensionale così fatto: [2, id1, id2, 2, id3, id4, ...], in cui 2 è il numero di
                                                  #    punti di connettività e i successivi 2 punti sono gli indici dei vertici che definiscono il segmento. Nel caso di triangoli
                                                  #    sarebbe [3, id1, id2, id3, 3, id5, id5, id6, ...].
                                                  # .reshape(-1, 3) cambia forma da vettore monodimensionale a matrice ("quante righe serve"x3). quindi in uscita avrò un oggetto
                                                  # del tipo: [3,10,11; 2,11,12; ...].
                                                  # [:, 1:] serve a prendere tutte le righe ma escludere la prima colonna. 
    
    # Crea una lista di adiacenza
    adj = {}                              # adj è un dizionario, una sorta di struttura. Nel dizionario posso attribuire a una chiave un valore o una serie di valori.
    for i, j in lines:                    # Quando faccio adj.setdefault(a, []) sto dicendo "se la chiave A non esiste, creala e attribuiscile una lista vuota". in questo modo se faccio:
        adj.setdefault(i, []).append(j)   #                       adj[A]     -->       mi resituisce una lista vuota 
        adj.setdefault(j, []).append(i)   # Quando faccio adj.setdefault(a, []).append(j) sto dicendo quale elemento aggiungere alla lista associata alla chiave A. in questo modo se faccio:
                                          #                       adj[A]     -->       mi restituisce j
                                          # Se alla chiave A ho associato più elementi posso accedere all'elemento i-esimo con adj[A][i-1].
                                          # in questo ciclo ho:
                                          #                      lines -> matrice n*2 : nella riga k-esima ho gli indici dei vertici connessi al segmento k-esimo
                                          #                      i,j -> riga di lines : vertici del segmento in esame nel ciclo for
                                          #                      adj.setdefault(i, []).append(j) -> (se non c'è) crea la chiave relativa al vertice i: inserisci il vertice a cui è connesso nella lista associata.
                                          #       (...) ripeti per ogni vertice (...) alla fine ho una chiave per ogni vertice che mi dice quali sono i vertici ad esso connesso (prima e dopo di lui)
    # Cammina lungo il bordo
    start_node = lines[0][0]       # prendo l'indice del primo vertice del primo segmento
    ordered_idx = [start_node]     # Creo una lista di vertici che andrò piano piano a riempire mettendoli in ordine di connettività.
    visited = {start_node}         # Creo un insieme di vertici che sono già stati messi in ordine. é come una lista ma solo più efficiente per verificare se un elemento è già presente o no.
    
    for _ in range(len(adj) - 1):             # Per tutti gli elementi del dizionario meno uno (il primo l'ho già messo fuori dal ciclo), quindi per tutti i vertici meno uno
        current = ordered_idx[-1]             # ordered_idx[-1], "-1" -> ultimo elemento della lista. Partiamo dall'ultimo elemento inserito in lista
        neighbors = adj.get(current, [])      # neighbors = adj.get(current, [])  --> andiamo a leggere la lista associata a quel vertice: leggeremo i due vertici adiacenti (prima e dopo di lui)
        next_node = None                      # inizializzo la variabile di appoggio in cui mettere il vertice successivo
        for n in neighbors:                   # valutiamo tutti gli elementi (2 in questo caso) della lista associata a "current", se ne trovo uno che non è ancora in visited allora
            if n not in visited:              #                              lo metto in next_node --> esco dal for (tanto deve essere solo uno)
                next_node = n
                break
        if next_node is None: break           # Se next_node è nullo ho già messo tutti i vertici, quindi ho finito di percorrere il bordo
        ordered_idx.append(next_node)
        visited.add(next_node)
    return edge_mesh.points[ordered_idx]

def stitch_boundaries_proportional(edge_a, edge_b):
    # 1. Ordina i punti in modo topologico (seguendo i segmenti)
    pts_a = order_points_by_connectivity(edge_a.clean())
    pts_b = order_points_by_connectivity(edge_b.clean())
    n_a, n_b = len(pts_a), len(pts_b)  #leggo da quanti punti sono composti i bordi
    # 2. Allineamento iniziale (punto più vicino)
    dist_matrix = np.linalg.norm(pts_a[:, None] - pts_b[None, :], axis=2)      # "pts_a[:, None]" : Trasforma la matrice pts_a (Na*2) in un volume (Na*1*2)
                                                                               # "pts_b[None, :]" : Trasforma la matrice pts_b (Nb*2) in un volume (1*Nb*2)
                                                                               # "pts_a[:, None] - pts_b[None" : Volume differenza Na*Nb*2. Per ogni coppia di punti salvati in pts_a
                                                                               #                                 ed in pts_b, calcolo la differenza.
                                                                               # "np.linalg.norm(..., axis=2)" : Calcola la norma delle differenze.
    
    start_b = np.argmin(dist_matrix[0])         # dist_matrix[0] mi da tutte le distanze tra il PRIMO PUNTO DI A e TUTTI I PUNTI DI B. Prendo L'INDICE IN CUI C'E' il minimo.
    pts_b = np.roll(pts_b, -start_b, axis=0)    # scorro il vettore pts_b facendolo partire dall'indice start_b
    faces = []
    i, j = 0, 0
    offset_b = n_a
    while i < n_a or j < n_b:
        curr_a = i % n_a
        curr_b = j % n_b
        next_a = (i + 1) % n_a
        next_b = (j + 1) % n_b
        # Rapporto di avanzamento
        progress_a = i / n_a
        progress_b = j / n_b
        # Se siamo rimasti indietro sul bordo A rispetto al B, avanziamo su A
        if progress_a <= progress_b and i < n_a:
            faces.append([3, curr_a, next_a, curr_b + offset_b])
            i += 1
        elif j < n_b:
            faces.append([3, curr_a, next_b + offset_b, curr_b + offset_b])
            j += 1
        else:
            break
    # Chiusura finale dell'ultimo triangolo
    faces.append([3, 0, 0 + offset_b, (n_b-1) + offset_b])
    all_points = np.vstack([pts_a, pts_b])
    return pv.PolyData(all_points, faces)


# FUNZIONI PER DATI INGRESSO RETE NEURALE--------------------------------------------------------------------
def compute_curvature_offline(points, k=16):
    points = torch.from_numpy(points).float()
    N, _ = points.shape
    # Calcolo distanze e KNN
    dist = torch.cdist(points.unsqueeze(0), points.unsqueeze(0)) # [1, N, N]
    knn_idx = dist.topk(k=k, largest=False)[1].squeeze(0)  # [N, k]
    # Recupero vicini
    neighbors = points[knn_idx] # [N, k, 3]
    # Calcolo matrice di covarianza locale
    mean = neighbors.mean(dim=1, keepdim=True) # [N, 1, 3]
    diff = neighbors - mean
    cov = torch.matmul(diff.transpose(1, 2), diff) / k # [N, 3, 3]
    # Autovalori (il più piccolo indica la variazione lungo la normale)
    eigvals = torch.linalg.eigvalsh(cov) # [N, 3]
    # Curvatura superficiale approssimata
    curvature = eigvals[:, 0] / (eigvals.sum(dim=1) + 1e-8)
    return curvature.unsqueeze(-1).numpy()

def apply_pca_alignment(points, normals):
    """
    Allinea la nuvola di punti secondo le componenti principali.
    Punti e Normali vengono ruotati nel sistema locale.
    """
    # 1. Centratura (Porta il baricentro in 0,0,0)
    centroid = np.mean(points, axis=0)
    pts_c = points - centroid
    # 2. Calcolo Matrice di Covarianza e Autovettori
    # pts_c è [N, 3], cov è [3, 3]
    cov = np.dot(pts_c.T, pts_c) / points.shape[0]
    eigenvalues, eigenvectors = np.linalg.eig(cov)
    # 3. Ordinamento autovettori (dal più grande al più piccolo)
    idx = eigenvalues.argsort()[::-1]
    eigenvectors = eigenvectors[:, idx]
    # 4. Proiezione (Rotazione nel nuovo sistema)
    # Ora l'asse X è la direzione di massima estensione, Z la minima (spessore)
    pts_aligned = np.dot(pts_c, eigenvectors)
    normals_aligned = np.dot(normals, eigenvectors)
    # 5. Correzione Ambivalenza (IMPORTANTE)
    # La PCA non sa se il cranio è "faccia in su o in giù". 
    # Forziamo la maggior parte delle normali a puntare verso +Z.
    if np.mean(normals_aligned[:, 2]) < 0:
        pts_aligned[:, 2] *= -1
        normals_aligned[:, 2] *= -1
    # Facciamo lo stesso per X e Y per coerenza (usando la simmetria dei punti)
    if np.mean(pts_aligned[:, 0]) < 0:
        pts_aligned[:, 0] *= -1
        normals_aligned[:, 0] *= -1  
    return pts_aligned, normals_aligned

def farthest_point_sampling(points, k):
    N = points.shape[0]
    centroids = np.zeros(k, dtype=int)
    distances = np.ones(N) * 1e10
    farthest = np.random.randint(0, N)
    for i in range(k):
        centroids[i] = farthest
        centroid = points[farthest]
        dist = np.sum((points - centroid) ** 2, axis=1)
        mask = dist < distances
        distances[mask] = dist[mask]
        farthest = np.argmax(distances)
    return centroids


# FUNZIONI PER SLICING
def back_transform_trajectory(traj_rot, R_3x3, center):
    """
    Riporta posizioni (e opzionalmente direzioni) nel sistema originale.
    traj_rot: (N,3) solo posizioni, oppure (N,6) posizioni + vettore direzione
    """
    pos = traj_rot[:, :3]
    pos_back = rotate_points_back(pos, R_3x3, center)
    if traj_rot.shape[1] == 6:
        dirs = traj_rot[:, 3:6]
        # I vettori direzione si ruotano senza traslazione
        dirs_back = (R_3x3.T @ dirs.T).T
        return np.hstack([pos_back, dirs_back])
    return pos_back

# Funzione chiusura sottovolumi per slicing multimateriale
def stitch_boundaries_proportional_multimaterial(edge_a, edge_b, flip):
    # 1. Ordina i punti in modo topologico (seguendo i segmenti)
    pts_a = order_points_by_connectivity(edge_a.clean())
    pts_b = order_points_by_connectivity(edge_b.clean())
    if flip:
        pts_b = pts_b[::-1].copy()
    n_a, n_b = len(pts_a), len(pts_b)  #leggo da quanti punti sono composti i bordi
    # 2. Allineamento iniziale (punto più vicino)
    dist_matrix = np.linalg.norm(pts_a[:, None] - pts_b[None, :], axis=2)      # "pts_a[:, None]" : Trasforma la matrice pts_a (Na*2) in un volume (Na*1*2)
                                                                               # "pts_b[None, :]" : Trasforma la matrice pts_b (Nb*2) in un volume (1*Nb*2)
                                                                               # "pts_a[:, None] - pts_b[None" : Volume differenza Na*Nb*2. Per ogni coppia di punti salvati in pts_a
                                                                               #                                 ed in pts_b, calcolo la differenza.
                                                                               # "np.linalg.norm(..., axis=2)" : Calcola la norma delle differenze.
    
    start_b = np.argmin(dist_matrix[0])         # dist_matrix[0] mi da tutte le distanze tra il PRIMO PUNTO DI A e TUTTI I PUNTI DI B. Prendo L'INDICE IN CUI C'E' il minimo.
    pts_b = np.roll(pts_b, -start_b, axis=0)    # scorro il vettore pts_b facendolo partire dall'indice start_b
    faces = []
    i, j = 0, 0
    offset_b = n_a
    while i < n_a or j < n_b:
        curr_a = i % n_a
        curr_b = j % n_b
        next_a = (i + 1) % n_a
        next_b = (j + 1) % n_b
        # Rapporto di avanzamento
        progress_a = i / n_a
        progress_b = j / n_b
        # Se siamo rimasti indietro sul bordo A rispetto al B, avanziamo su A
        if progress_a <= progress_b and i < n_a:
            faces.append([3, curr_a, next_a, curr_b + offset_b])
            i += 1
        elif j < n_b:
            faces.append([3, curr_a, next_b + offset_b, curr_b + offset_b])
            j += 1
        else:
            break
    # Chiusura finale dell'ultimo triangolo
    faces.append([3, 0, 0 + offset_b, (n_b-1) + offset_b])
    all_points = np.vstack([pts_a, pts_b])
    return pv.PolyData(all_points, faces)

