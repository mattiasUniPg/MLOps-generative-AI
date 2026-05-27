"""
Product3D-AI — Blender Dataset Generator
=========================================
Genera dataset sintetici multi-view 2D e matrici multi-dimensionali per
la generazione di asset 3D fotorealistici da immagini di prodotto.

Pipeline:
  1. Carica mesh 3D in Blender via Python API (bpy)
  2. Renderizza N viste con parametri camera distribuiti sulla sfera
  3. Esporta immagini RGBA + depth map + normal map per ogni vista
  4. Costruisce tensori multi-view [N_views, C, H, W] per il training
  5. Calcola la matrice di feature multi-scala DINOv2 per ogni vista

Author: AI Engineer Portfolio Project
Stack:  Python 3.10 · bpy 4.x · PyTorch · OpenCV · Hugging Face Transformers
"""

import os
import sys
import json
import math
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoFeatureExtractor, AutoModel
from PIL import Image

# Configurazione logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("Product3D.Dataset")


# ─────────────────────────────────────────────
# DATACLASS CONFIG
# ─────────────────────────────────────────────

@dataclass
class BlenderRenderConfig:
    """Parametri di rendering Blender per la generazione dataset."""

    mesh_dir: str = "data/meshes"
    output_dir: str = "data/renders"
    n_views: int = 32                    # viste per oggetto
    image_size: int = 512
    camera_distance: float = 2.5
    elevation_min: float = -10.0        # gradi
    elevation_max: float = 45.0
    use_hdri: bool = True
    hdri_dir: str = "data/hdri"
    render_engine: str = "CYCLES"       # CYCLES | EEVEE
    samples: int = 64
    device: str = "GPU"

    # Multi-modal output per vista
    render_rgb: bool = True
    render_depth: bool = True
    render_normal: bool = True
    render_mask: bool = True            # alpha mask per matting

    # Dataset splits
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    # test = 1 - train - val


@dataclass
class MultiViewTensorConfig:
    """Config per la costruzione dei tensori multi-view/multi-dimensionali."""

    n_views: int = 32
    image_size: int = 256               # resize per training
    channels: int = 4                   # RGBA
    use_depth: bool = True
    use_normal: bool = True
    depth_channels: int = 1
    normal_channels: int = 3
    dino_model: str = "facebook/dinov2-base"
    dino_feature_dim: int = 768
    cache_features: bool = True


# ─────────────────────────────────────────────
# BLENDER CAMERA SAMPLER
# ─────────────────────────────────────────────

class SphericalCameraSampler:
    """
    Campiona posizioni camera sulla semisfera superiore attorno all'oggetto.
    Usa distribuzione quasi-uniforme di Fibonacci per evitare clustering
    ai poli — critico per dataset 3D bilanciati.
    """

    def __init__(self, n_views: int, distance: float,
                 elev_min: float = -10.0, elev_max: float = 45.0):
        self.n_views = n_views
        self.distance = distance
        self.elev_min = math.radians(elev_min)
        self.elev_max = math.radians(elev_max)

    def fibonacci_sphere(self) -> np.ndarray:
        """
        Genera N punti quasi-uniformi sulla semisfera usando la spirale
        di Fibonacci. Output: array [N, 3] di coordinate cartesiane.
        """
        golden_ratio = (1 + math.sqrt(5)) / 2
        points = []

        for i in range(self.n_views):
            theta = 2 * math.pi * i / golden_ratio          # azimuth
            # elev interpolata linearmente tra min e max
            t = i / max(self.n_views - 1, 1)
            phi = self.elev_min + t * (self.elev_max - self.elev_min)

            x = self.distance * math.cos(phi) * math.cos(theta)
            y = self.distance * math.cos(phi) * math.sin(theta)
            z = self.distance * math.sin(phi)
            points.append([x, y, z])

        return np.array(points, dtype=np.float32)

    def get_camera_matrix(self, pos: np.ndarray,
                           target: np.ndarray = None) -> np.ndarray:
        """
        Calcola la matrice view 4x4 dato posizione camera e target.
        Restituisce matrice camera-to-world usata da Zero123++ e TRELLIS.
        """
        if target is None:
            target = np.zeros(3)

        forward = target - pos
        forward /= np.linalg.norm(forward) + 1e-8

        up = np.array([0, 0, 1], dtype=np.float32)
        right = np.cross(forward, up)
        if np.linalg.norm(right) < 1e-6:
            up = np.array([0, 1, 0], dtype=np.float32)
            right = np.cross(forward, up)
        right /= np.linalg.norm(right) + 1e-8
        up = np.cross(right, forward)

        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, 0] = right
        c2w[:3, 1] = up
        c2w[:3, 2] = -forward
        c2w[:3, 3] = pos
        return c2w

    def sample_all(self) -> list[dict]:
        """Restituisce lista di dict con posizione e matrice camera per ogni vista."""
        positions = self.fibonacci_sphere()
        cameras = []
        for i, pos in enumerate(positions):
            c2w = self.get_camera_matrix(pos)
            cameras.append({
                "view_id": i,
                "position": pos.tolist(),
                "c2w": c2w.tolist(),
                "azimuth": math.degrees(math.atan2(pos[1], pos[0])),
                "elevation": math.degrees(math.asin(pos[2] / self.distance)),
            })
        return cameras


# ─────────────────────────────────────────────
# BLENDER RENDER SCRIPT (eseguito via subprocess)
# ─────────────────────────────────────────────

BLENDER_SCRIPT = '''
"""
Script eseguito all'interno di Blender via bpy.
Carica mesh, configura camera e luci, renderizza multi-view.
Viene chiamato da BlenderDatasetGenerator tramite subprocess.
"""
import bpy
import json
import sys
import os
import math

def setup_scene(cfg: dict):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = cfg["render_engine"]
    scene.render.resolution_x = cfg["image_size"]
    scene.render.resolution_y = cfg["image_size"]
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True

    if cfg["render_engine"] == "CYCLES":
        scene.cycles.samples = cfg["samples"]
        scene.cycles.device = cfg["device"]
        # Abilita GPU se disponibile
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "CUDA"
        for device in prefs.devices:
            device.use = True

    return scene

def load_mesh(mesh_path: str):
    ext = os.path.splitext(mesh_path)[1].lower()
    if ext == ".obj":
        bpy.ops.import_scene.obj(filepath=mesh_path)
    elif ext == ".glb" or ext == ".gltf":
        bpy.ops.import_scene.gltf(filepath=mesh_path)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=mesh_path)

    # Centra e normalizza la mesh nell'origine
    obj = bpy.context.selected_objects[0]
    bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="BOUNDS")
    obj.location = (0, 0, 0)

    # Scala per bounding box unitaria
    dims = obj.dimensions
    max_dim = max(dims)
    if max_dim > 0:
        obj.scale = (1/max_dim, 1/max_dim, 1/max_dim)
    bpy.ops.object.transform_apply(scale=True)
    return obj

def setup_camera(scene, pos: list, target: list = [0, 0, 0]):
    cam = bpy.data.cameras.new("RenderCam")
    cam_obj = bpy.data.objects.new("RenderCam", cam)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_obj.location = pos

    # Punta la camera al target
    direction = [target[i] - pos[i] for i in range(3)]
    from mathutils import Vector, Matrix
    cam_obj.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()
    cam.lens = 35.0     # mm — corrisponde a FOV ~54°
    return cam_obj

def render_view(scene, output_path: str, render_depth: bool, render_normal: bool):
    scene.render.filepath = output_path
    bpy.ops.render.render(write_still=True)

    if render_depth or render_normal:
        setup_compositor_passes(scene, output_path, render_depth, render_normal)

def setup_compositor_passes(scene, base_path, depth, normal):
    scene.use_nodes = True
    nodes = scene.node_tree.nodes
    links = scene.node_tree.links
    nodes.clear()

    rl = nodes.new("CompositorNodeRLayers")
    rl.location = (0, 0)

    if depth:
        norm_node = nodes.new("CompositorNodeNormalize")
        norm_node.location = (300, -100)
        out_depth = nodes.new("CompositorNodeOutputFile")
        out_depth.location = (600, -100)
        out_depth.base_path = os.path.dirname(base_path)
        out_depth.file_slots[0].path = os.path.basename(base_path).replace(".png", "_depth")
        links.new(rl.outputs["Depth"], norm_node.inputs[0])
        links.new(norm_node.outputs[0], out_depth.inputs[0])

    if normal:
        out_normal = nodes.new("CompositorNodeOutputFile")
        out_normal.location = (600, -300)
        out_normal.base_path = os.path.dirname(base_path)
        out_normal.file_slots[0].path = os.path.basename(base_path).replace(".png", "_normal")
        links.new(rl.outputs["Normal"], out_normal.inputs[0])

# Entry point
if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:]
    config_path, mesh_path, cameras_path, output_dir = argv

    with open(config_path) as f:
        cfg = json.load(f)
    with open(cameras_path) as f:
        cameras = json.load(f)

    scene = setup_scene(cfg)
    obj = load_mesh(mesh_path)

    for cam_data in cameras:
        view_id = cam_data["view_id"]
        pos = cam_data["position"]
        out_path = os.path.join(output_dir, f"view_{view_id:04d}.png")
        cam_obj = setup_camera(scene, pos)
        render_view(scene, out_path, cfg["render_depth"], cfg["render_normal"])
        bpy.data.objects.remove(cam_obj)
        print(f"Rendered view {view_id:04d}")

    print("RENDER_COMPLETE")
'''


# ─────────────────────────────────────────────
# MULTI-VIEW TENSOR BUILDER
# ─────────────────────────────────────────────

class MultiViewTensorBuilder:
    """
    Costruisce tensori multi-dimensionali dalle immagini renderizzate.

    Output tensors per ogni oggetto:
    - rgb_tensor:    [N_views, 4, H, W]   — RGBA normalizzato [0,1]
    - depth_tensor:  [N_views, 1, H, W]   — depth normalizzata
    - normal_tensor: [N_views, 3, H, W]   — normal map [-1,1]
    - dino_features: [N_views, 768]        — feature DINOv2 per vista
    - camera_matrix: [N_views, 4, 4]       — matrici camera-to-world
    - plucker_embed: [N_views, H, W, 6]    — embedding Plücker per ray conditioning
    """

    def __init__(self, cfg: MultiViewTensorConfig):
        self.cfg = cfg
        self.img_size = cfg.image_size
        self._dino_extractor = None
        self._dino_model = None

    def _load_dino(self):
        if self._dino_model is None:
            log.info(f"Loading DINOv2: {self.cfg.dino_model}")
            self._dino_extractor = AutoFeatureExtractor.from_pretrained(self.cfg.dino_model)
            self._dino_model = AutoModel.from_pretrained(self.cfg.dino_model)
            self._dino_model.eval()
            if torch.cuda.is_available():
                self._dino_model = self._dino_model.cuda()

    def load_rgba(self, path: str) -> torch.Tensor:
        """Carica immagine RGBA e restituisce tensore [4, H, W] in [0,1]."""
        img = Image.open(path).convert("RGBA")
        img = img.resize((self.img_size, self.img_size), Image.LANCZOS)
        t = torch.from_numpy(np.array(img)).float() / 255.0
        return t.permute(2, 0, 1)  # [4, H, W]

    def load_depth(self, path: str) -> torch.Tensor:
        """Carica depth map e restituisce tensore [1, H, W] normalizzato."""
        if not os.path.exists(path):
            return torch.zeros(1, self.img_size, self.img_size)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (self.img_size, self.img_size))
        t = torch.from_numpy(img).float() / 255.0
        return t.unsqueeze(0)

    def load_normal(self, path: str) -> torch.Tensor:
        """Carica normal map e restituisce tensore [3, H, W] in [-1,1]."""
        if not os.path.exists(path):
            return torch.zeros(3, self.img_size, self.img_size)
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))
        t = torch.from_numpy(img).float() / 127.5 - 1.0   # [-1, 1]
        return t.permute(2, 0, 1)

    @torch.no_grad()
    def extract_dino_features(self, rgb_tensor: torch.Tensor) -> torch.Tensor:
        """
        Estrae feature DINOv2 [CLS] per ogni vista.
        Input:  [N_views, 4, H, W]
        Output: [N_views, 768]
        """
        self._load_dino()
        device = next(self._dino_model.parameters()).device
        rgb_only = rgb_tensor[:, :3]  # [N, 3, H, W]

        # Resize a 224 per DINOv2
        rgb_224 = F.interpolate(rgb_only, size=(224, 224), mode="bilinear", align_corners=False)
        rgb_224 = rgb_224.to(device)

        features = []
        batch_size = 8
        for i in range(0, len(rgb_224), batch_size):
            batch = rgb_224[i:i+batch_size]
            out = self._dino_model(pixel_values=batch)
            cls_feat = out.last_hidden_state[:, 0]   # CLS token [B, 768]
            features.append(cls_feat.cpu())

        return torch.cat(features, dim=0)   # [N_views, 768]

    def compute_plucker_embeddings(self,
                                    cameras: list[dict],
                                    H: int, W: int) -> torch.Tensor:
        """
        Calcola embeddings di Plücker per ogni raggio del frustum.
        Usati come conditioning geometrico nei modelli di generazione 3D.

        Formula Plücker: (d, o × d) dove d è direzione raggio, o è origine camera.
        Output: [N_views, H, W, 6]
        """
        fov = math.radians(54.0)
        fx = fy = W / (2 * math.tan(fov / 2))
        cx, cy = W / 2, H / 2

        embeddings = []
        for cam in cameras:
            c2w = torch.tensor(cam["c2w"], dtype=torch.float32)  # [4,4]
            R = c2w[:3, :3]
            t = c2w[:3, 3]

            # Griglia di pixel [H, W, 2]
            ys = torch.arange(H).float()
            xs = torch.arange(W).float()
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

            # Direzioni nello spazio camera
            dirs_cam = torch.stack([
                (grid_x - cx) / fx,
                -(grid_y - cy) / fy,
                -torch.ones_like(grid_x)
            ], dim=-1)  # [H, W, 3]

            # Direzioni nel world space
            dirs_world = (R @ dirs_cam.reshape(-1, 3).T).T.reshape(H, W, 3)
            dirs_world = F.normalize(dirs_world, dim=-1)

            # Embedding Plücker: [d, o × d]
            o = t.reshape(1, 1, 3).expand(H, W, 3)
            moment = torch.cross(o.reshape(-1, 3),
                                  dirs_world.reshape(-1, 3), dim=-1)
            moment = moment.reshape(H, W, 3)

            plucker = torch.cat([dirs_world, moment], dim=-1)  # [H, W, 6]
            embeddings.append(plucker)

        return torch.stack(embeddings, dim=0)  # [N_views, H, W, 6]

    def build_object_tensor(self, render_dir: str,
                             cameras: list[dict]) -> dict[str, torch.Tensor]:
        """
        Costruisce il dict di tensori multi-view per un singolo oggetto.

        Returns:
            {
              "rgb":      [N, 4, H, W],
              "depth":    [N, 1, H, W],
              "normal":   [N, 3, H, W],
              "dino":     [N, 768],
              "c2w":      [N, 4, 4],
              "plucker":  [N, H, W, 6],
            }
        """
        n = len(cameras)
        log.info(f"Building tensors for {n} views in {render_dir}")

        rgb_list, depth_list, normal_list = [], [], []

        for cam in cameras:
            vid = cam["view_id"]
            rgb_path   = os.path.join(render_dir, f"view_{vid:04d}.png")
            depth_path = os.path.join(render_dir, f"view_{vid:04d}_depth.png")
            norm_path  = os.path.join(render_dir, f"view_{vid:04d}_normal.png")

            rgb_list.append(self.load_rgba(rgb_path))
            depth_list.append(self.load_depth(depth_path))
            normal_list.append(self.load_normal(norm_path))

        rgb_t    = torch.stack(rgb_list)    # [N, 4, H, W]
        depth_t  = torch.stack(depth_list)  # [N, 1, H, W]
        normal_t = torch.stack(normal_list) # [N, 3, H, W]

        dino_t   = self.extract_dino_features(rgb_t)  # [N, 768]
        c2w_t    = torch.tensor([c["c2w"] for c in cameras])  # [N, 4, 4]
        plucker  = self.compute_plucker_embeddings(
            cameras, self.img_size, self.img_size)   # [N, H, W, 6]

        return {
            "rgb":     rgb_t,
            "depth":   depth_t,
            "normal":  normal_t,
            "dino":    dino_t,
            "c2w":     c2w_t,
            "plucker": plucker,
        }


# ─────────────────────────────────────────────
# PYTORCH DATASET
# ─────────────────────────────────────────────

class MultiView3DDataset(Dataset):
    """
    PyTorch Dataset per il training del modello generativo 3D.
    Ogni sample contiene tensori multi-view + conditioning features.

    Struttura attesa su disco:
    data/
      renders/
        object_0001/
          view_0000.png ... view_0031.png
          view_0000_depth.png ...
          view_0000_normal.png ...
          cameras.json
        object_0002/
          ...
      features/           ← cache DINOv2 pre-calcolate
        object_0001.pt
        ...
    """

    def __init__(self, root_dir: str,
                 cfg: MultiViewTensorConfig,
                 split: str = "train",
                 conditioning_views: int = 1,
                 target_views: int = 4):
        self.root_dir = Path(root_dir)
        self.cfg = cfg
        self.split = split
        self.conditioning_views = conditioning_views
        self.target_views = target_views
        self.builder = MultiViewTensorBuilder(cfg)

        # Lista oggetti nel split
        manifest_path = self.root_dir / f"splits/{split}.json"
        if manifest_path.exists():
            with open(manifest_path) as f:
                self.object_ids = json.load(f)
        else:
            # Fallback: tutti gli oggetti in renders/
            renders_dir = self.root_dir / "renders"
            self.object_ids = sorted([d.name for d in renders_dir.iterdir()
                                       if d.is_dir()])
            log.warning(f"No split manifest found, using all {len(self.object_ids)} objects")

        log.info(f"Dataset [{split}]: {len(self.object_ids)} objects")

    def __len__(self) -> int:
        return len(self.object_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        obj_id = self.object_ids[idx]
        obj_dir = self.root_dir / "renders" / obj_id
        feat_cache = self.root_dir / "features" / f"{obj_id}.pt"

        # Carica cameras
        with open(obj_dir / "cameras.json") as f:
            cameras = json.load(f)

        # Carica o calcola tensori
        if self.cfg.cache_features and feat_cache.exists():
            tensors = torch.load(feat_cache, weights_only=True)
        else:
            tensors = self.builder.build_object_tensor(str(obj_dir), cameras)
            if self.cfg.cache_features:
                feat_cache.parent.mkdir(parents=True, exist_ok=True)
                torch.save(tensors, feat_cache)

        # Campiona viste: conditioning (input) + target (da predire)
        n_views = tensors["rgb"].shape[0]
        all_idxs = torch.randperm(n_views)
        cond_idxs  = all_idxs[:self.conditioning_views]
        target_idxs = all_idxs[self.conditioning_views:
                                 self.conditioning_views + self.target_views]

        return {
            "object_id":   obj_id,
            # Input al modello
            "cond_rgb":    tensors["rgb"][cond_idxs],         # [1, 4, H, W]
            "cond_dino":   tensors["dino"][cond_idxs],        # [1, 768]
            "cond_c2w":    tensors["c2w"][cond_idxs],         # [1, 4, 4]
            # Target da ricostruire
            "target_rgb":  tensors["rgb"][target_idxs],       # [V, 4, H, W]
            "target_depth": tensors["depth"][target_idxs],    # [V, 1, H, W]
            "target_c2w":  tensors["c2w"][target_idxs],       # [V, 4, 4]
            "target_plucker": tensors["plucker"][target_idxs],# [V, H, W, 6]
            # Features globali
            "dino_all":    tensors["dino"],                    # [N, 768]
        }


def build_dataloaders(root_dir: str,
                       cfg: MultiViewTensorConfig,
                       batch_size: int = 4,
                       num_workers: int = 4) -> dict[str, DataLoader]:
    """Costruisce train/val/test DataLoader."""
    loaders = {}
    for split in ["train", "val", "test"]:
        ds = MultiView3DDataset(root_dir, cfg, split=split)
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=(split == "train"),
            persistent_workers=(num_workers > 0),
        )
    return loaders


if __name__ == "__main__":
    # Smoke test del camera sampler
    sampler = SphericalCameraSampler(n_views=32, distance=2.5)
    cameras = sampler.sample_all()
    print(f"Generated {len(cameras)} camera poses")
    print(f"View 0: azimuth={cameras[0]['azimuth']:.1f}°, "
          f"elevation={cameras[0]['elevation']:.1f}°")

    # Test tensor shapes
    cfg = MultiViewTensorConfig(n_views=4, image_size=64, cache_features=False)
    builder = MultiViewTensorBuilder(cfg)

    # Mock cameras per test shapes
    mock_cameras = cameras[:4]
    plucker = builder.compute_plucker_embeddings(mock_cameras, 64, 64)
    print(f"Plucker embeddings shape: {plucker.shape}")   # [4, 64, 64, 6]
    print("Dataset module OK")
