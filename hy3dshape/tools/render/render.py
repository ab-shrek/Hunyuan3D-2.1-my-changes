# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

# For avoidance of doubts, Hunyuan 3D means the large language models and
# their software and algorithms, including trained model weights, parameters (including
# optimizer states), machine-learning model code, inference-enabling code, training-enabling code,
# fine-tuning enabling code and other elements of the foregoing made publicly available
# by Tencent in accordance with TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT.


import argparse, sys, os, math, re, glob
from typing import *
import trimesh
import numpy as np
import json
import glob
import random
import shutil
import cv2

"""=============== TRIMESH ==============="""

# trimesh can load many formats directly
SUPPORTED_FORMATS = {
    "obj", "glb", "gltf", "stl", "ply", "dae", "fbx", "off", "3ds", "x3d", "xml"
}

EXT = {
    'PNG': 'png',
    'JPEG': 'jpg',
    'OPEN_EXR': 'exr',
    'TIFF': 'tiff',
    'BMP': 'bmp',
    'HDR': 'hdr',
    'TARGA': 'tga'
}

PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]

def radical_inverse(base, n):
    val = 0
    inv_base = 1.0 / base
    inv_base_n = inv_base
    while n > 0:
        digit = n % base
        val += digit * inv_base_n
        n //= base
        inv_base_n *= inv_base
    return val

def halton_sequence(dim, n):
    return [radical_inverse(PRIMES[dim], n) for dim in range(dim)]

def hammersley_sequence(dim, n, num_samples):
    return [n / num_samples] + halton_sequence(dim - 1, n)

def sphere_hammersley_sequence(n, num_samples, offset=(0, 0)):
    u, v = hammersley_sequence(2, n, num_samples)
    u += offset[0] / num_samples
    v += offset[1]
    u = 2 * u if u < 0.25 else 2 / 3 * u + 1 / 3
    theta = np.arccos(1 - 2 * u) - np.pi / 2
    phi = v * 2 * np.pi
    return [phi, theta]

def trellis_cond_camera_sequence(num_cond_views):
    yaws = []
    pitchs = []
    offset = (np.random.rand(), np.random.rand())
    for i in range(num_cond_views):
        y, p = sphere_hammersley_sequence(i, num_cond_views, offset)
        yaws.append(y)
        pitchs.append(p)
    fov_min, fov_max = 10, 70
    radius_min = np.sqrt(3) / 2 / np.sin(fov_max / 360 * np.pi)
    radius_max = np.sqrt(3) / 2 / np.sin(fov_min / 360 * np.pi)
    k_min = 1 / radius_max**2
    k_max = 1 / radius_min**2
    ks = np.random.uniform(k_min, k_max, (1000000,))
    radius = [1 / np.sqrt(k) for k in ks]
    fov = [2 * np.arcsin(np.sqrt(3) / 2 / r) for r in radius]

    views = [{'hangle': y, 'vangle': p, 'cam_dis': r, 'fov': f, 'proj_type': 0} \
             for y, p, r, f in zip(yaws, pitchs, radius, fov)]
    return views

def orthogonal_camera_sequence():
    yaws = [-0.5 * np.pi, 0, 0.5 * np.pi, np.pi, -0.5 * np.pi, -0.5 * np.pi]
    pitchs = [0, 0, 0, 0, 0.5 * np.pi, -0.5 * np.pi]
    radius = [1.5 for i in range(6)]
    fov = [1.5 * np.arcsin(np.sqrt(3) / 2 / r) for r in radius]
    views = [{'hangle': y, 'vangle': p, 'cam_dis': r, 'fov': f, 'proj_type': 1} \
             for y, p, r, f in zip(yaws, pitchs, radius, fov)]
    return views


def switch_to_mr_render(render_base_color, output_nodes):
    """Rendering function - trimesh does not support rendering. This is a stub."""
    # NOTE: trimesh does not support rendering operations
    # This function would need a rendering engine (e.g., pyrender, Open3D, or Blender)
    pass

def switch_to_color_render(output_nodes):
    """Rendering function - trimesh does not support rendering. This is a stub."""
    # NOTE: trimesh does not support rendering operations
    # This function would need a rendering engine (e.g., pyrender, Open3D, or Blender)
    pass

# def ConvertNormalMap(input_exr, output_jpg):
#     import OpenEXR
#     import Imath
#     file = OpenEXR.InputFile(input_exr)
#     channels = file.header()['channels'].keys()

#     # Get the image data
#     data_window = file.header()['dataWindow']
#     width = data_window.max.x - data_window.min.x + 1
#     height = data_window.max.y - data_window.min.y + 1

#     # Read the X, Y, and Z channels as 32-bit floats
#     x_channel = np.frombuffer(file.channel('X', Imath.PixelType(Imath.PixelType.FLOAT)), dtype=np.float32)
#     y_channel = np.frombuffer(file.channel('Y', Imath.PixelType(Imath.PixelType.FLOAT)), dtype=np.float32)
#     z_channel = np.frombuffer(file.channel('Z', Imath.PixelType(Imath.PixelType.FLOAT)), dtype=np.float32)

#     # Reshape the channels into 2D arrays
#     x_channel = x_channel.reshape((height, width))
#     y_channel = y_channel.reshape((height, width))
#     z_channel = z_channel.reshape((height, width))

#     # Stack the channels to create a 3D array
#     normal = np.stack((x_channel, y_channel, z_channel), axis=-1)
#     normal = ((normal * 0.5 + 0.5) * 255).astype('uint8')
#     cv2.imwrite(output_jpg, normal)


def ConvertNormalMap(input_exr, output_jpg):
    # Read EXR file with OpenCV (returns float32 image)
    exr_img = cv2.imread(input_exr, cv2.IMREAD_UNCHANGED)
    if exr_img is None:
        raise RuntimeError(f"Failed to load EXR file: {input_exr}")
    print(f"EXR shape: {exr_img.shape}, dtype: {exr_img.dtype}")
    normal = ((exr_img * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)
    cv2.imwrite(output_jpg, normal)
    print(f"Saved normal map to {output_jpg}")


gidx = 0
def ConvertDepthMap(input_exr, output_png, resolution_x=512, resolution_y=512, 
                    cam_type='PERSP', extrinsic_matrix=None, 
                    ortho_scale=1.2, focal_length=16, sensor_width=32, sensor_height=32):
    """Convert depth map from EXR to PNG. Camera parameters must be provided."""
    
    if extrinsic_matrix is None:
        extrinsic_matrix = np.eye(4)
    
    exr_img = cv2.imread(input_exr, cv2.IMREAD_UNCHANGED)
    if exr_img is None:
        raise RuntimeError(f"Failed to load EXR file: {input_exr}")

    print(f"EXR shape: {exr_img.shape}, dtype: {exr_img.dtype}")

    depth_channel = exr_img[:, :, 0] if exr_img.ndim == 3 else exr_img

    # filter 
    depth_channel = depth_channel.copy()
    depth_channel[depth_channel > 1e9] = 0

    cx = resolution_x / 2.0
    cy = resolution_y / 2.0

    if cam_type == 'ORTHO':
        aspect_ratio = resolution_x / resolution_y
        near = 0.1
        far = 100.0

        left = -ortho_scale / 2
        right = ortho_scale / 2
        top = (ortho_scale / 2) / aspect_ratio
        bottom = -top

        proj_matrix = np.array((
            (2/(right-left), 0, 0, -(right+left)/(right-left)),
            (0, 2/(top-bottom), 0, -(top+bottom)/(top-bottom)),
            (0, 0, -2/(far-near), -(far+near)/(far-near)),
            (0, 0, 0, 1)
        ))
    else:
        sensor_size = sensor_width
        fit = 'HORIZONTAL'

        if fit == 'HORIZONTAL':
            scale = resolution_x / sensor_size
        else:
            scale = resolution_y / sensor_size

        fx = focal_length * scale
        fy = focal_length * scale

        K = np.array([
            [fx, 0,  cx],
            [0,  fy, cy],
            [0,  0,   1]
        ])

    mask = (depth_channel.reshape(-1) == 0)
    jj, ii = np.meshgrid(np.arange(resolution_x), np.arange(resolution_y))
    jj = jj + 0.5
    ii = ii + 0.5

    if cam_type == 'ORTHO':
        cam_pos = np.stack((
            (jj - cx) * (1.0 / (resolution_x - 1) * ortho_scale),
            (ii - cy) * (1.0 / (resolution_y - 1) * ortho_scale),
            depth_channel
        ), axis=-1)
    else:
        image_pos = np.stack((jj * depth_channel, ii * depth_channel, depth_channel), axis=-1)
        cam_pos = image_pos @ np.linalg.inv(K).T

    cam_pos[..., 1:] = -cam_pos[..., 1:]

    world_pos = cam_pos @ extrinsic_matrix[:3, :3].T + extrinsic_matrix[:3, 3].reshape(1, 1, 3)
    world_pos = world_pos.reshape(-1, 3)
    world_pos[mask] = 0
    world_pos = world_pos.reshape(cam_pos.shape)
    world_pos = np.stack((world_pos[..., 0], world_pos[..., 2], -world_pos[..., 1]), axis=-1)

    img_out = np.clip((0.5 + world_pos) * 255, 0, 255).astype('uint8')
    cv2.imwrite(output_png, img_out)
    print(f"Saved depth map to {output_png}")


# Global variables to store render settings (since trimesh doesn't render)
_render_resolution = 512
_render_engine = 'CYCLES'

def init_render(engine='CYCLES', resolution=512, geo_mode=False):
    """Initialize render settings - trimesh does not support rendering. This stores settings only."""
    global _render_resolution, _render_engine
    _render_resolution = resolution
    _render_engine = engine
    # NOTE: trimesh does not support rendering operations
    # This function stores settings but actual rendering would need a rendering engine
    
def init_nodes(save_depth=False, save_normal=False, save_albedo=False, save_mr = False, save_mist=False):
    """Initialize render nodes - trimesh does not support rendering. Returns empty dicts."""
    # NOTE: trimesh does not support rendering operations
    # This function returns empty structures as placeholders
    if not any([save_depth, save_normal, save_albedo, save_mist]):
        return {}, {}, []
    outputs = {}
    spec_nodes = {}
    composite_nodes = []
    # Store flags for potential use with external rendering engines
    return outputs, spec_nodes, composite_nodes

# Global scene storage (trimesh doesn't have a persistent scene)
_scene_meshes = []

def init_scene() -> None:
    """Resets the scene to a clean state using trimesh."""
    global _scene_meshes
    _scene_meshes = []

# Global camera storage
_camera_params = {
    'location': np.array([0, 0, 0]),
    'rotation': np.array([0, 0, 0]),
    'sensor_width': 32,
    'sensor_height': 32,
    'type': 'PERSP',
    'lens': 16,
    'ortho_scale': 1.2
}

def init_camera():
    """Initialize camera - trimesh does not support cameras. Returns camera parameters dict."""
    global _camera_params
    _camera_params = {
        'location': np.array([0, 0, 0]),
        'rotation': np.array([0, 0, 0]),
        'sensor_width': 32,
        'sensor_height': 32,
        'type': 'PERSP',
        'lens': 16,
        'ortho_scale': 1.2
    }
    return _camera_params

def init_lighting():
    """Initialize lighting - trimesh does not support lighting. Returns empty dict."""
    # NOTE: trimesh does not support lighting operations
    # This function returns empty dict as placeholder
    return {}


def load_object(object_path: str) -> None:
    """Loads a model with a supported file extension into the scene using trimesh.

    Args:
        object_path (str): Path to the model file.

    Raises:
        ValueError: If the file extension is not supported.

    Returns:
        None
    """
    global _scene_meshes
    file_extension = object_path.split(".")[-1].lower()
    if file_extension is None:
        raise ValueError(f"Unsupported file type: {object_path}")

    if file_extension == "usdz":
        # trimesh doesn't support USDZ, try loading as GLB if possible
        raise ValueError("USDZ format not supported by trimesh. Please convert to GLB/OBJ/PLY first.")

    if file_extension not in SUPPORTED_FORMATS and file_extension != "blend":
        raise ValueError(f"File extension '{file_extension}' not supported by trimesh")

    print(f"Loading object from {object_path}")
    
    if file_extension == "blend":
        raise ValueError("Blender .blend files not supported by trimesh. Please export to OBJ/GLB/PLY first.")
    
    # Load with trimesh
    try:
        mesh = trimesh.load(object_path, process=False)
        if isinstance(mesh, trimesh.Scene):
            # Extract all meshes from scene
            for name, geometry in mesh.geometry.items():
                if isinstance(geometry, trimesh.Trimesh):
                    _scene_meshes.append(geometry)
        elif isinstance(mesh, trimesh.Trimesh):
            _scene_meshes.append(mesh)
        else:
            # Try to convert to mesh
            if hasattr(mesh, 'triangles'):
                _scene_meshes.append(mesh)
            else:
                raise ValueError(f"Could not extract mesh from {object_path}")
    except Exception as e:
        raise ValueError(f"Failed to load {object_path} with trimesh: {e}")
        
def delete_invisible_objects() -> None:
    """Deletes all invisible objects in the scene - trimesh doesn't have visibility concept."""
    # trimesh doesn't have visibility concept, so this is a no-op
    pass
        
def split_mesh_normal():
    """Split mesh normals - trimesh handles normals automatically."""
    # trimesh computes normals automatically, no need to split
    global _scene_meshes
    for mesh in _scene_meshes:
        if isinstance(mesh, trimesh.Trimesh):
            mesh.vertex_normals  # Force computation of normals
            
def delete_custom_normals():
    """Delete custom normals - trimesh doesn't store custom normals separately."""
    # trimesh computes normals from geometry, no custom normals to delete
    pass

def override_material():
    """Override material - trimesh doesn't support materials in the same way."""
    # trimesh doesn't support material overrides like Blender
    pass

def unhide_all_objects() -> None:
    """Unhides all objects in the scene - trimesh doesn't have visibility concept."""
    # trimesh doesn't have visibility concept
    pass
        
def convert_to_meshes() -> None:
    """Converts all objects in the scene to meshes - trimesh only works with meshes."""
    # trimesh only works with meshes, so this is a no-op
    pass
        
def triangulate_meshes() -> None:
    """Triangulates all meshes in the scene using trimesh."""
    global _scene_meshes
    triangulated = []
    for mesh in _scene_meshes:
        if isinstance(mesh, trimesh.Trimesh):
            # Ensure mesh is triangulated
            if not mesh.is_volume:
                mesh.process()  # This will triangulate if needed
                triangulated.append(mesh)
        else:
            triangulated.append(mesh)
    _scene_meshes = triangulated

def scene_bbox() -> Tuple[np.ndarray, np.ndarray]:
    """Returns the bounding box of the scene using trimesh.

    Returns:
        Tuple[np.ndarray, np.ndarray]: The minimum and maximum coordinates of the bounding box.
    """
    global _scene_meshes
    if not _scene_meshes:
        raise RuntimeError("no objects in scene to compute bounding box for")
    
    bbox_min = np.array([math.inf, math.inf, math.inf])
    bbox_max = np.array([-math.inf, -math.inf, -math.inf])
    
    for mesh in _scene_meshes:
        if isinstance(mesh, trimesh.Trimesh):
            mesh_bbox = mesh.bounds
            bbox_min = np.minimum(bbox_min, mesh_bbox[0])
            bbox_max = np.maximum(bbox_max, mesh_bbox[1])
    
    return bbox_min, bbox_max

def normalize_scene() -> Tuple[float, np.ndarray]:
    """Normalizes the scene by scaling and translating it to fit in a unit cube centered
    at the origin using trimesh.

    Returns:
        Tuple[float, np.ndarray]: The scale factor and the offset applied to the scene.
    """
    global _scene_meshes
    bbox_min, bbox_max = scene_bbox()
    scale = 1.0 / max(bbox_max - bbox_min)
    
    # Apply scale and translation to all meshes
    offset = -(bbox_min + bbox_max) / 2.0
    
    for mesh in _scene_meshes:
        if isinstance(mesh, trimesh.Trimesh):
            # Translate to center
            mesh.apply_translation(offset)
            # Scale to fit unit cube
            mesh.apply_scale(scale)
    
    return scale, offset

def get_transform_matrix(cam_params: dict) -> list:
    """Get transform matrix from camera parameters."""
    # Extract location and create rotation matrix from camera params
    location = cam_params.get('location', np.array([0, 0, 0]))
    rotation = cam_params.get('rotation', np.array([0, 0, 0]))
    
    # Create rotation matrix from Euler angles (ZYX order)
    if Rotation is not None:
        r = Rotation.from_euler('zyx', rotation, degrees=False)
        rotation_matrix = r.as_matrix()
    else:
        # Fallback: create identity rotation matrix if scipy not available
        rotation_matrix = np.eye(3)
    
    matrix = []
    for ii in range(3):
        a = []
        for jj in range(3):
            a.append(float(rotation_matrix[ii][jj]))
        a.append(float(location[ii]))
        matrix.append(a)
    matrix.append([0, 0, 0, 1])
    return matrix

    
def main(arg):
    os.makedirs(arg.output_folder, exist_ok=True)

    if arg.geo_mode:
        views = trellis_cond_camera_sequence(arg.views)
        arg.save_mesh = True
    else:
        views = orthogonal_camera_sequence()
        arg.save_albedo = True
        arg.save_mr = True
        arg.save_normal = True
        arg.save_depth = True
        arg.save_mesh = False
    
    # Initialize context
    init_render(engine=arg.engine, resolution=arg.resolution, geo_mode=arg.geo_mode)
    outputs, spec_nodes, composite_nodes = init_nodes(
        save_depth=arg.save_depth,
        save_normal=arg.save_normal,
        save_albedo=arg.save_albedo,
        save_mist=arg.save_mist
    )
    if arg.object.endswith(".blend"):
        delete_invisible_objects()
    else:
        init_scene()
        load_object(arg.object)
        if arg.split_normal:
            split_mesh_normal()
        # delete_custom_normals()
    print('[INFO] Scene initialized.')
    
    # normalize scene
    scale, offset = normalize_scene()
    print('[INFO] Scene normalized.')
    
    # Initialize camera and lighting
    cam = init_camera()
    init_lighting()
    print('[INFO] Camera and lighting initialized.')

    # Override material
    #if arg.geo_mode:
    #    override_material()
    
    # Create a list of views
    to_export = {
        "aabb": [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        "scale": float(scale),
        "offset": [float(offset[0]), float(offset[1]), float(offset[2])],
        "frames": []
    }

    for i, view in enumerate(views):
        # Update camera parameters
        global _camera_params
        _camera_params['location'] = np.array([
            view['cam_dis'] * np.cos(view['hangle']) * np.cos(view['vangle']),
            view['cam_dis'] * np.sin(view['hangle']) * np.cos(view['vangle']),
            view['cam_dis'] * np.sin(view['vangle'])
        ])
        _camera_params['lens'] = 16 / np.tan(view['fov'] / 2)
        
        if view['proj_type'] == 1:
            _camera_params['type'] = "ORTHO"
            _camera_params['ortho_scale'] = 1.2
        else:
            _camera_params['type'] = "PERSP"

        # NOTE: trimesh does not support rendering
        # Rendering operations would need to be done with a separate rendering engine
        # (e.g., pyrender, Open3D, or Blender)
        print(f"[WARNING] Rendering not supported by trimesh. Skipping render for view {i}")
        
        # Render the scene (stub - actual rendering would need external engine)
        if not arg.geo_mode:
            switch_to_mr_render(False, composite_nodes)
            # bpy.ops.render.render(write_still=True)  # Not available with trimesh
            switch_to_color_render(composite_nodes)

        # bpy.ops.render.render(write_still=True)  # Not available with trimesh
        # bpy.context.view_layer.update()  # Not available with trimesh
        
        # NOTE: File outputs would be generated by rendering engine
        # The following assumes rendering outputs exist (would need external renderer)
        for name, output in outputs.items():
            # Output file paths would be set by rendering engine
            pass
        
        if not arg.geo_mode:
            # These would be generated by rendering engine
            normal_exr_path = os.path.join(arg.output_folder, f'{i:03d}_normal.exr')
            depth_exr_path = os.path.join(arg.output_folder, f'{i:03d}_depth.exr')
            if os.path.exists(normal_exr_path):
                ConvertNormalMap(normal_exr_path, 
                                 os.path.join(arg.output_folder, f'{i:03d}_normal.jpg'))
            if os.path.exists(depth_exr_path):
                ConvertDepthMap(depth_exr_path, 
                                os.path.join(arg.output_folder, f'{i:03d}_pos.jpg'),
                                resolution_x=_render_resolution,
                                resolution_y=_render_resolution,
                                cam_type=_camera_params['type'],
                                extrinsic_matrix=np.eye(4),  # Would need actual camera matrix
                                ortho_scale=_camera_params.get('ortho_scale', 1.2),
                                focal_length=_camera_params.get('lens', 16),
                                sensor_width=_camera_params.get('sensor_width', 32),
                                sensor_height=_camera_params.get('sensor_height', 32))
                if os.path.exists(normal_exr_path):
                    os.remove(normal_exr_path)
                if os.path.exists(depth_exr_path):
                    os.remove(depth_exr_path)

        # Save camera parameters
        metadata = {
            "file_path": f'{i:03d}.png',
            "camera_angle_x": view['fov'],
            'proj_type': view['proj_type'],
            'azimuth': view['hangle'],
            'elevation': view['vangle'],
            'cam_dis': view['cam_dis'],
            "transform_matrix": get_transform_matrix(_camera_params)
        }
        to_export["frames"].append(metadata)

    # Save the camera parameters
    transform_path = os.path.join(arg.output_folder, 'transforms.json')
    with open(transform_path, 'w') as f:
        json.dump(to_export, f, indent=4)
        
    if arg.save_mesh:
        # triangulate meshes
        unhide_all_objects()
        convert_to_meshes()
        triangulate_meshes()
        print('[INFO] Meshes triangulated.')
        
        # export ply mesh using trimesh
        global _scene_meshes
        if _scene_meshes:
            if len(_scene_meshes) == 1:
                _scene_meshes[0].export(os.path.join(arg.output_folder, 'mesh.ply'))
            else:
                # Combine multiple meshes into a scene
                scene = trimesh.Scene(_scene_meshes)
                scene.export(os.path.join(arg.output_folder, 'mesh.ply'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Renders given obj file by rotation a camera around it.')
    parser.add_argument('--views', type=int, default=24, 
        help='JSON string of views. Contains a list of {yaw, pitch, radius, fov} object.')
    parser.add_argument('--object', type=str, 
        help='Path to the 3D model file to be rendered.')
    parser.add_argument('--output_folder', type=str, default='/tmp', 
        help='The path the output will be dumped to.')
    parser.add_argument('--resolution', type=int, default=512, 
        help='Resolution of the images.')
    parser.add_argument('--engine', type=str, default='CYCLES', 
        help='Blender internal engine for rendering. E.g. CYCLES, BLENDER_EEVEE, ...')
    parser.add_argument('--geo_mode', action='store_true', 
        help='Geometry mode for rendering.')
    parser.add_argument('--save_depth', action='store_true', 
        help='Save the depth maps.')
    parser.add_argument('--save_normal', action='store_true', 
        help='Save the normal maps.')
    parser.add_argument('--save_albedo', action='store_true', 
        help='Save the albedo maps.')
    parser.add_argument('--save_mr', action='store_true', 
        help='Save the MR maps.')
    parser.add_argument('--save_mist', action='store_true', 
        help='Save the mist distance maps.')
    parser.add_argument('--split_normal', action='store_true', 
        help='Split the normals of the mesh.')
    parser.add_argument('--save_mesh', action='store_true', 
        help='Save the mesh as a .ply file.')
    argv = sys.argv[sys.argv.index("--") + 1:]
    args = parser.parse_args(argv)

    main(args)
