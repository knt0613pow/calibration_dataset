from omegaconf import OmegaConf
import numpy as np
import os
import time
import wandb
import random
import imageio
import logging
import argparse

import torch
from tools.eval import do_evaluation
from utils.misc import import_str
from utils.backup import backup_project
from utils.logging import MetricLogger, setup_logging
from models.video_utils import render_images, save_videos
from datasets.driving_dataset import DrivingDataset
import cv2
import matplotlib.cm as cm

logger = logging.getLogger()
current_time = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())

def set_seeds(seed=31):
    """
    Fix random seeds.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


from plyfile import PlyData, PlyElement
def storePly(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
             ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
             ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]

    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb.clip(0, 255)), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)

def save_pcd_ascii(file_path, points):
    """
    Save point cloud data in ASCII PCD format with fields x, y, z, intensity.
    
    Args:
        file_path (str): Output file name.
        points (numpy.ndarray): N x 4 array (x, y, z, intensity).
    """
    points = np.vstack((points, np.array([0, 0, 0, 0])))
    num_points = points.shape[0]

    # PCD file header
    header = f"""# .PCD v0.7 - Point Cloud Data file format
VERSION 0.7
FIELDS x y z intensity
SIZE 4 4 4 4
TYPE F F F F
COUNT 1 1 1 1
WIDTH {num_points}
HEIGHT 1
VIEWPOINT 0 0 0 1 0 0 0
POINTS {num_points}
DATA ascii
"""

    # Save file
    with open(file_path, "w") as f:
        f.write(header)
        np.savetxt(f, points, fmt="%.6f")  # Save data in x y z intensity format

def save_intrinsics(file_path, intrinsics):
    """
    Save camera intrinsics to a text file.
    
    Args:
        file_path (str): Output file name.
        intrinsics (numpy.ndarray): N x 3 x 3 camera intrinsics matrix.
    """
    with open(file_path, "w") as f:
        for idx, intr in enumerate(intrinsics):
            f.write(f"# CAM{int(idx)}:\n")
            for i in range(3):
                f.write(f"{intr[i][0]} {intr[i][1]} {intr[i][2]}\n")

def save_extrinsics(file_path, extrinsics):
    """
    Save camera extrinsics to a text file.
    
    Args:
        file_path (str): Output file name.
        extrinsics (numpy.ndarray): N x 4 x 4 camera extrinsics matrix.
    """
    with open(file_path, "w") as f:
        for idx, extr in enumerate(extrinsics):
            f.write(f"{extr[0][0]} {extr[0][1]} {extr[0][2]} {extr[0][3]} {extr[1][0]} {extr[1][1]} {extr[1][2]} {extr[1][3]} {extr[2][0]} {extr[2][1]} {extr[2][2]} {extr[2][3]} {extr[3][0]} {extr[3][1]} {extr[3][2]} {extr[3][3]}\n")

def save_cam_to_lidar(file_path, cam_to_lidar, idx):
    """
    Save camera to lidar transformation to a text file.
    
    Args:
        file_path (str): Output file name.
        cam_to_lidar (numpy.ndarray): 4 x 4 camera to lidar transformation matrix.
    """
    with open(file_path, "w") as f:
        # f.write(f"# CAM{int(idx)}:\n")
        # for i in range(4):
            # f.write(f"{cam_to_lidar[i][0]} {cam_to_lidar[i][1]} {cam_to_lidar[i][2]} {cam_to_lidar[i][3]}\n")
        f.write(f"{idx} {cam_to_lidar[0][0]} {cam_to_lidar[0][1]} {cam_to_lidar[0][2]} {cam_to_lidar[0][3]} {cam_to_lidar[1][0]} {cam_to_lidar[1][1]} {cam_to_lidar[1][2]} {cam_to_lidar[1][3]} {cam_to_lidar[2][0]} {cam_to_lidar[2][1]} {cam_to_lidar[2][2]} {cam_to_lidar[2][3]} {cam_to_lidar[3][0]} {cam_to_lidar[3][1]} {cam_to_lidar[3][2]} {cam_to_lidar[3][3]}\n")

def save_cam_to_lidar_gt(file_path, cam_to_lidar_gt):
    """
    Save camera to lidar ground truth transformation to a text file.
    
    Args:
        file_path (str): Output file name.
        cam_to_lidar_gt (numpy.ndarray): N x 4 x 4 camera to lidar ground truth transformation matrix.
    """
    with open(file_path, "w") as f:
        for idx, cam_to_lidar in enumerate(cam_to_lidar_gt):
            # f.write(f"# CAM{int(idx)}:\n")
            # for i in range(4):
                # f.write(f"{cam_to_lidar[i][0]} {cam_to_lidar[i][1]} {cam_to_lidar[i][2]} {cam_to_lidar[i][3]}\n")
            f.write(f"{idx} {cam_to_lidar[0][0]} {cam_to_lidar[0][1]} {cam_to_lidar[0][2]} {cam_to_lidar[0][3]} {cam_to_lidar[1][0]} {cam_to_lidar[1][1]} {cam_to_lidar[1][2]} {cam_to_lidar[1][3]} {cam_to_lidar[2][0]} {cam_to_lidar[2][1]} {cam_to_lidar[2][2]} {cam_to_lidar[2][3]} {cam_to_lidar[3][0]} {cam_to_lidar[3][1]} {cam_to_lidar[3][2]} {cam_to_lidar[3][3]}\n")

def setup(args):
    # get config
    cfg = OmegaConf.load(args.config_file)
    
    # parse datasets
    args_from_cli = OmegaConf.from_cli(args.opts)
    if "dataset" in args_from_cli:
        cfg.dataset = args_from_cli.pop("dataset")
        
    assert "dataset" in cfg or "data" in cfg, \
        "Please specify dataset in config or data in config"
        
    if "dataset" in cfg:
        dataset_type = cfg.pop("dataset")
        dataset_cfg = OmegaConf.load(
            os.path.join("configs", "datasets", f"{dataset_type}.yaml")
        )
        # merge data
        cfg = OmegaConf.merge(cfg, dataset_cfg)
    
    # merge cli
    cfg = OmegaConf.merge(cfg, args_from_cli)
    
    output_dir = os.path.join(args.output_root, f"{cfg.data.dataset}_scene{cfg.data.scene_idx}" )
    cfg.output_dir = output_dir
    os.makedirs(output_dir, exist_ok=True)
    for folder in ["images", "lidar", "params", "pcds", "debug"] :
        os.makedirs(os.path.join(output_dir, folder), exist_ok=True)
    
    # log_dir = os.path.join(args.output_root, args.project, args.run_name)
    
    # update config and create log dir
    # cfg.log_dir = log_dir
    # os.makedirs(log_dir, exist_ok=True)
    # for folder in ["images", "videos", "metrics", "configs_bk", "buffer_maps", "backup"]:
    #     os.makedirs(os.path.join(log_dir, folder), exist_ok=True)
    

    # setup random seeds
    set_seeds(cfg.seed)

    return cfg

def main(args):
    cfg = setup(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    # build dataset
    dataset = DrivingDataset(data_cfg=cfg.data)
    # dataset.pixel_source, lidar_source, full/train/test_image_set, full/train/test_lidar_set
    # 1. set self.data_path
    # 2. set self.end_timestep, self.start_timestep
    # 3. self.layout
    # 4. self.pixel_source, self.lidar_source with self.build_data_source()
        # set self.pixel_source
            # load_data() -> load_cameras() -> 
            # unique_cam_idx
            # unique_img_idx
        # set self.lidar_source
        #check _unique_normalized_timestamps
    # 6. self.project_lidar_pts_on_images(delete_out_of_view_points=True)
        # for each images, find closest lidar idx , 
        # and set dataset.lidar_ousrce.visible_maks and dataset.lidar_source.colors
        # and set dataset.pixel_source.camera_data[cam_idx].lidar_depth_maps
        # and delete out of view points
        
    # 7. self.aabb = self.get_aabb()
    
    # check undistort
    

    
    # WaymoLiDARSource.load_data() -> load_calibrations() -> load_lidar()
    # load_calibartion  : self.lidar_to_worlds
    # load_lidar        : self.origins, self.directions, self.ranges, self.colors
    # ptx_xyz : self.origins + self.directions * self.ranges # defined in SceneLida
    
    
    # 1. save images
    img_folder = os.path.join(cfg.output_dir, "images")
    cams  = dataset.pixel_source.camera_data
    for idx, cam in cams.items():
        cam_folder = os.path.join(img_folder, f"image_{str(idx).zfill(2)}")
        os.makedirs(cam_folder, exist_ok=True)
        imgs = cam.images.cpu().numpy() # (N, H, W, 3)
        for img_idx, img in enumerate(imgs):
            # use zfill to make 6 digit number
            _path  = os.path.join(cam_folder, f"{str(img_idx).zfill(6)}.png")
            imageio.imwrite(_path, (img*255).astype(np.uint8))
            # imageio.imwrite(os.path.join(cam_folder, f"{0:06}.png".format(img_idx)), (img*255).astype(np.uint8))
            print(f"save image at {_path}")
        

    
    # 2. save pcds per frames
    pcd_folder = os.path.join(cfg.output_dir, "pcds")
    
    for idx, xyzi in enumerate(dataset.lidar_source.pts_xyzi_per_frame):
        xyzi = xyzi.cpu().numpy()
        _path = os.path.join(pcd_folder, f"{str(idx).zfill(6)}.pcd")
        save_pcd_ascii(_path, xyzi)
        print(f"save pcd at {_path}")
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyzi[:, :3])
        pcd.colors = o3d.utility.Vector3dVector(np.tile(xyzi[:, 3].reshape(-1, 1), (1, 3)))
        o3d.io.write_point_cloud(os.path.join(pcd_folder, str(idx).zfill(6) + '.ply'), pcd)

    pcd_origin_folder = os.path.join(cfg.output_dir, "pcds_origin")
    os.makedirs(pcd_origin_folder, exist_ok=True)
    for idx, xyzi in enumerate(dataset.lidar_source.raw_xyzi_per_frame_lidarcoords):
        xyzi = xyzi.cpu().numpy()
        _path = os.path.join(pcd_origin_folder, f"{str(idx).zfill(6)}.pcd")
        save_pcd_ascii(_path, xyzi)
        print(f"save origin pcd at {_path}")
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyzi[:, :3])
        pcd.colors = o3d.utility.Vector3dVector(np.tile(xyzi[:, 3].reshape(-1, 1), (1, 3)))
        o3d.io.write_point_cloud(os.path.join(pcd_origin_folder, str(idx).zfill(6) + '.ply'), pcd)
    
    # 3. save lidar ply
    
    dataset.lidar_source.delete_invisible_pts()
    xyz = dataset.lidar_source.pts_xyz.cpu()
    rgb = dataset.lidar_source.colors.cpu() * 255
    # _path = os.path.join(cfg.output_dir, "lidar", "colorized_pc.ply")
    _path = os.path.join(cfg.output_dir, "lidar", "rgb_map.ply")
    storePly(_path, xyz.cpu(), rgb.cpu())
    print(f"save lidar at {_path}")

    if hasattr(dataset.lidar_source, 'intensities'):
        intensities = dataset.lidar_source.intensities.cpu().numpy()
        xyzi = np.concatenate([xyz.cpu().numpy(), intensities.squeeze()[:, None]], axis=1)
        _path = os.path.join(cfg.output_dir, "lidar", "intensity_pc.pcd")
        save_pcd_ascii(_path, xyzi)
        print(f"save lidar intensity pcd at {_path}")
    
    
    
    # 4. save params
    cams  = dataset.pixel_source.camera_data
    prams_foldr = os.path.join(cfg.output_dir, "params")
    intrs = [] # (CAM, 3, 3)
    cam_extrs = [] # (CAM, F, 4, 4)
    lidar_extrs = None # (F, 4, 4)
    c2ls = [] # (CAM, 4, 4)

    for idx, cam in cams.items():
        c2w = cam.cam_to_worlds
        intr = cam.intrinsics
        cam_extrs.append(c2w)
        intrs.append(intr[0])
        
    intrs = np.stack(intrs, axis=0)
    cam_extrs = np.stack(cam_extrs, axis=0)
    
    lidar_extrs = dataset.lidar_source.lidar_to_worlds.cpu().numpy()
    if dataset.type == "waymo":
        # check datsets.waymo.waymo_utils convert_range_iamge_to_point_cloud_flow 
        # L330 : extrinsic = np.reshape(np.array(c.extrinsic.transform), [4, 4])
        lidar2ego = [-0.8504865341879281, -0.5259818651729412, -0.0039664435203652, 1.43, 0.5259712102094771, -0.8504953567614055, 0.0034545850789270546, 0.0, -0.00519049090013963, 0.0008518429921999778, 0.9999861664881832, 2.184, 0.0, 0.0, 0.0, 1.0]
        lidar2ego = np.array(lidar2ego).reshape(4, 4)
        lidar2ego[:3, :3] = np.eye(3)
        ego2lidar = np.linalg.inv(lidar2ego)
        
        
    elif dataset.type == "pandaset":
        # pandaset's lidar coordinate is defined as ego coordinate
        # ego coordinate is defined on ground plane
        # to compensate this, we use front lidar's extrinsics # check ISSUE
        # https://github.com/scaleapi/pandaset-devkit/issues/71
        # https://github.com/scaleapi/pandaset-devkit/issues/67
        #  https://github.com/scaleapi/pandaset-devkit/blob/f7447e0581546e0cee0cf4c15b71891c9c1a6396/docs/static_extrinsic_calibration.yaml
        
        #      rotation: {w: 0.021475754959146356, x: -0.002060907279494794, y: 0.01134678181520767, z: 0.9997028534282365}
        # translation: {x: -0.000451117754, y: -0.605646431446, z: -0.301525235176}
        # Note that front gt extrinsic is different described in the document https://arxiv.org/pdf/2112.12610
            # x axis : right // y axis : front // z axis : up
        # front_camera:
        # extrinsic:
        #     transform:
        #     rotation: {w: 0.016213200031258722, x: 0.0030578899383849464, y: 0.7114721800418571,
        #         z: -0.7025205466606356}
        #     translation: {x: 0.0002585796504896516, y: -0.03907777167811011, z: -0.0440125762408362}
        from scipy.spatial.transform import Rotation as R
        rot = R.from_quat([0.016213200031258722, 0.0030578899383849464, 0.7114721800418571, -0.7025205466606356])
        fc2l = np.eye(4)
        fc2l[:3, :3] = rot.as_matrix()
        fc2l[:3, 3] = [0.0002585796504896516, -0.03907777167811011, -0.0440125762408362]
        
        fc2w = cam_extrs[0] 
        ego2w = lidar_extrs
        ego2fc = np.linalg.inv(fc2w) @ ego2w # (FC W) @ (W E) = (FC E) # (F, 4, 4)
        
        ego2fc_r  = R.from_matrix(ego2fc[:, :3, :3]).mean().as_matrix()
        ego2fc_t = ego2fc[:, :3, 3].mean(axis=0)
        ego2fc_avg = np.eye(4)
        ego2fc_avg[:3, :3] = ego2fc_r
        ego2fc_avg[:3, 3] = ego2fc_t
        
        # lidar2ego = np.linalg.inv(ego2fc_avg) @ np.linalg.inv(fc2l) # (E FC) @ (FC L)
        ego2lidar = fc2l @ ego2fc_avg # (L FC) @ ( FC E)
        # lidar2ego = np.linalg.inv(ego2lidar) # (L E)
        
        l2al =  np.eye(4) # lidar to alingned lidar # aligned lidar : x right, y front, z up
        l2al[:3 , :3] = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
        
        ego2lidar = l2al @ ego2lidar # (AL L) @ (L E) 
        lidar2ego =  np.linalg.inv(ego2lidar)
        
    else :
        lidar2ego = np.eye(4)

    # normalized coordinate with lidar_extrs[0]  # lidar_extrs[0] = I
    
    # lidar_extrs_inv = np.linalg.inv(lidar_extrs[0])  # world to Lidar / LW
    # cam_extrs = lidar_extrs_inv @ cam_extrs  # world to lidar @ cam to world  / LW @ WC # cam to lidar
    # lidar_extrs = lidar_extrs_inv @ lidar_extrs 

    
    
    
    lidar_extrs = lidar_extrs @ lidar2ego   #  (WE @ EL) = (WL)
    
    
    
    
    # export cam2lidars for each cam and lidar # (CAM, F, 4, 4)
    cam2lidars =( np.linalg.inv(lidar_extrs) @ cam_extrs) # (LW@ WC)
    for idx, cam2lidar in enumerate(cam2lidars):
        
        if not np.allclose(cam2lidar,cam2lidar[0], atol=1e-2):
            print("cam2lidar not equal")
            from scipy.spatial.transform import Rotation as R
            r = R.from_matrix(cam2lidar[:, :3, :3])
            t = cam2lidar[:, :3, 3]
            mean = np.ones((4, 4))
            mean[:3, :3] = r.mean().as_matrix()
            mean[:3, 3] = t.mean(axis=0)
            c2ls.append(mean)
        else :
            c2ls.append(cam2lidar[0])
    c2ls = np.stack(c2ls, axis=0)
        
    
    
    assert intrs.shape[0] == cam_extrs.shape[0]
    assert cam_extrs.shape[1] == lidar_extrs.shape[0]
    
    _path =  os.path.join(prams_foldr, "lidars.txt")
    save_extrinsics(_path, lidar_extrs)
    print(f"save parmas at {_path}")
    
    _path =  os.path.join(prams_foldr, "intrinsics.txt")
    save_intrinsics(_path,  intrs)
    print(f"save parmas at {_path}")
    
    for idx, c2w in enumerate(cam_extrs):
        _path =  os.path.join(prams_foldr, f"cam{str(idx)}.txt")
        save_extrinsics(_path, c2w)
        print(f"save parmas at {_path}")
    
    for idx, c2l in enumerate(c2ls):
        _path =  os.path.join(prams_foldr, f"cam{str(idx)}_to_lidar.txt")
        save_cam_to_lidar(_path, c2l, idx)
        print(f"save parmas at {_path}")

    _path = os.path.join(prams_foldr, "cams_to_lidar_gt.txt")
    save_cam_to_lidar_gt(_path, c2ls)
    print(f"save parmas at {_path}")    
    
    if args.skip_debug:
        print("skip debug visualization export")
        return
    
    # 5. save debug image per frame
    debug_folder = os.path.join(cfg.output_dir, "debug")
    for idx, cam in cams.items():
        # cam.lidar_depth_maps  # (N, H, W)
        # cam.images  # (N, H, W, 3)
        debug_cam_folder = os.path.join(debug_folder, f"image_{str(idx).zfill(2)}")
        os.makedirs(debug_cam_folder, exist_ok=True)
        for img_idx, (img , depth_map) in enumerate(zip(cam.images, cam.lidar_depth_maps)):
            img , depth_map = img.cpu().numpy(), depth_map.cpu().numpy()
            img = (img*255).astype(np.uint8)
            depth_mask = (depth_map > 0)
            masked_depth = depth_map[depth_mask]
            scaled_depth = (masked_depth - masked_depth.min()) / (masked_depth.max() - masked_depth.min())
            scaled_depth = (scaled_depth * 255).astype(np.uint8).clip(0,255) # (N,)
            
            
            viridis_colormap = torch.tensor(cm.get_cmap("viridis")(torch.linspace(0, 1, 256))[:, :3] * 255) # (256, 3)
            
            colormap_depth = np.zeros((scaled_depth.shape[0], 3), dtype=np.uint8)
            
            for i, depth_value in enumerate(scaled_depth):
                colormap_depth[i] = viridis_colormap[depth_value]  
                
            img_ = np.zeros_like(img).astype(np.uint8)
            img_[depth_mask] = colormap_depth
            
            _path = os.path.join(debug_cam_folder, f"{str(img_idx).zfill(6)}.png")
            imageio.imwrite(_path, img_)
            
            img[depth_mask] = colormap_depth
            _path = os.path.join(debug_cam_folder, f"{str(img_idx).zfill(6)}_overray.png")
            imageio.imwrite(_path, img)
            print(f"save debug image at {_path}")

    debug_point_world = []
    for idx, (xyzi, extr) in enumerate(zip(dataset.lidar_source.raw_xyzi_per_frame_lidarcoords, lidar_extrs)):
        xyzi = xyzi.cpu().numpy()
        points = xyzi[:, :3]
        intensities = xyzi[:, 3]
        points_h = np.concatenate([points, np.ones((points.shape[0], 1))], axis=1)  # (N, 4)
        points_h_world = (extr @ points_h.T).T  # (N, 4)
        points_world = points_h_world[:, :3]
        xyzi_world = np.concatenate([points_world, intensities[:, None]], axis=1)
        debug_point_world.append(xyzi_world)
    debug_point_world = np.concatenate(debug_point_world, axis=0)  # (M, 3)
    import open3d as o3d
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(debug_point_world[:, :3])
    pcd.colors = o3d.utility.Vector3dVector(np.tile(debug_point_world[:, 3].reshape(-1, 1), (1, 3)))
    o3d.io.write_point_cloud(os.path.join(debug_folder, 'debug_world.ply'), pcd)


    for idx, cam in cams.items():
        # cam.lidar_depth_maps  # (N, H, W)
        # cam.images  # (N, H, W, 3)
        debug_cam_folder = os.path.join(debug_folder, f"image_{str(idx).zfill(2)}")
        os.makedirs(debug_cam_folder, exist_ok=True)
        for img_idx, (img , points) in enumerate(zip(cam.images, dataset.lidar_source.raw_xyzi_per_frame_lidarcoords)):
            img, points = img.cpu().numpy(), points.cpu().numpy()
            if cam.undistort:
                new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
                    cam.intrinsics[img_idx].cpu().numpy(),
                    cam.distortions[img_idx].cpu().numpy(),
                    (cam.WIDTH, cam.HEIGHT),
                    alpha=1,
                )
                intrinsic_4x4 = torch.nn.functional.pad(
                            torch.from_numpy(new_camera_matrix), (0, 1, 0, 1)
                        )
            else:
                intrinsic_4x4 = torch.nn.functional.pad(
                    cam.intrinsics[img_idx], (0, 1, 0, 1)
                )
            intrinsic_4x4[3, 3] = 1.0
            lidar2img = intrinsic_4x4 @ torch.tensor(c2ls[idx]).to(intrinsic_4x4.dtype).inverse()  # (4, 4)
            lidar2img = lidar2img.cpu().numpy()
            points = (lidar2img[:3, :3] @ points[:, :3].T + lidar2img[:3, 3:4]).T  # (N, 3)
            depth = points[:, 2]
            cam_points = points[:, :2] / (depth[..., None]+ 1e-8)  # (N, 2)
            valid_mask = (
                (cam_points[:, 0] >= 0)
                & (cam_points[:, 0] < cam.WIDTH)
                & (cam_points[:, 1] >= 0)
                & (cam_points[:, 1] < cam.HEIGHT)
                & (depth > 0)
            ) # (num_pts, )
            depth = depth[valid_mask]
            _cam_points = cam_points[valid_mask]
            depth_map = np.zeros((cam.HEIGHT, cam.WIDTH), dtype=np.float32)
            depth_map[_cam_points[:, 1].astype(np.int32), _cam_points[:, 0].astype(np.int32)] = depth
            img = (img*255).astype(np.uint8)
            depth_mask = (depth_map > 0)
            masked_depth = depth_map[depth_mask]
            scaled_depth = (masked_depth - masked_depth.min()) / (masked_depth.max() - masked_depth.min())
            scaled_depth = (scaled_depth * 255).astype(np.uint8).clip(0,255) # (N,)
            viridis_colormap = torch.tensor(cm.get_cmap("viridis")(torch.linspace(0, 1, 256))[:, :3] * 255) # (256, 3)
            colormap_depth = np.zeros((scaled_depth.shape[0], 3), dtype=np.uint8)
            for i, depth_value in enumerate(scaled_depth):
                colormap_depth[i] = viridis_colormap[depth_value]  
            img_ = np.zeros_like(img).astype(np.uint8)
            img_[depth_mask] = colormap_depth
            _path = os.path.join(debug_cam_folder, f"{str(img_idx).zfill(6)}_singleframe.png")
            imageio.imwrite(_path, img_)
            img[depth_mask] = colormap_depth
            _path = os.path.join(debug_cam_folder, f"{str(img_idx).zfill(6)}_singleframe_overray.png")
            imageio.imwrite(_path, img)
            print(f"save debug image at {_path}")
            
            
            
        
        
    
    
    
    
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Train Gaussian Splatting for a single scene")
    parser.add_argument("--config_file", help="path to config file", type=str)
    parser.add_argument("--output_root", default="./work_dirs/", help="path to save checkpoints and logs", type=str)
    
    # eval
    parser.add_argument("--resume_from", default=None, help="path to checkpoint to resume from", type=str)
    parser.add_argument("--render_video_postfix", type=str, default=None, help="an optional postfix for video")    
    
    # wandb logging part
    parser.add_argument("--enable_wandb", action="store_true", help="enable wandb logging")
    parser.add_argument("--entity", default="ziyc", type=str, help="wandb entity name")
    
    # viewer
    parser.add_argument("--enable_viewer", action="store_true", help="enable viewer")
    parser.add_argument("--viewer_port", type=int, default=8080, help="viewer port")
    parser.add_argument(
        "--skip_debug",
        action="store_true",
        help="skip exporting debug visualizations to speed up calibration data export",
    )
    
    # misc
    parser.add_argument("opts", help="Modify config options using the command-line", default=None, nargs=argparse.REMAINDER)
    
    args = parser.parse_args()
    final_step = main(args)


# waymo
#  CUDA_VISIBLE_DEVICES=0 python data_process.py    \
# --config_file configs/omnire.yaml     --output_root /data0/namtae/calibration --skip_debug dataset=waymo/5cams \
# data.scene_idx=23     data.start_timestep=0     data.end_timestep=-1 \ 
# data.pixel_source.load_sky_mask=False  data.pixel_source.load_dynamic_mask=False  \
# data.pixel_source.load_objects=False  data.pixel_source.load_smpl=False  \
# data.lidar_source.only_use_top_lidar=True data.delete_out_of_view_points=False