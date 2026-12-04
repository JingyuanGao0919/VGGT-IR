from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import pycolmap as pcm


def merge_tracks(pairs, min_views):
    parent, members = {}, {}

    def root(key):
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for a, b, matches in sorted(pairs, key=lambda pair: -len(pair[2])):
        for first, second in matches:
            x, y = (a, int(first)), (b, int(second))
            for key in (x, y):
                if key not in parent:
                    parent[key] = key
                    members[key] = {key[0]: key[1]}
            x, y = root(x), root(y)
            if x == y or members[x].keys() & members[y].keys():
                continue
            if len(members[x]) < len(members[y]):
                x, y = y, x
            parent[y] = x
            members[x].update(members.pop(y))
    return [sorted(m.items()) for m in members.values() if len(m) >= min_views]


def features(images, names, intrinsic):
    count = len(names)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        links = root / "images"
        links.mkdir()
        aliases = [f"{i:06d}{Path(n).suffix}" for i, n in enumerate(names)]
        for name, alias in zip(names, aliases):
            (links / alias).symlink_to((images / name).resolve())
        db_file = root / "features.db"
        params = intrinsic[[0, 1, 0, 1], [0, 1, 2, 2]]
        reader = pcm.ImageReaderOptions(camera_model="PINHOLE", camera_params=",".join(map(str, params)))
        extract = pcm.FeatureExtractionOptions(num_threads=4, use_gpu=False)
        extract.sift.max_num_features = 4096
        pcm.extract_features(
            db_file,
            links,
            image_names=aliases,
            camera_mode=pcm.CameraMode.SINGLE,
            reader_options=reader,
            extraction_options=extract,
            device=pcm.Device.cpu,
        )
        match = pcm.FeatureMatchingOptions(num_threads=4, use_gpu=False)
        verify = pcm.TwoViewGeometryOptions()
        verify.ransac.random_seed = 0
        if count <= 24:
            pcm.match_exhaustive(
                db_file, matching_options=match, verification_options=verify, device=pcm.Device.cpu
            )
        else:
            near = {(i, j) for i in range(count) for j in range(i + 1, min(i + 11, count))}
            pairs = near | set(combinations(range(0, count, 10), 2))
            pair_file = root / "pairs.txt"
            pair_file.write_text("".join(f"{aliases[i]} {aliases[j]}\n" for i, j in sorted(pairs)))
            pcm.match_image_pairs(
                db_file,
                pairing_options=pcm.ImportedPairingOptions(match_list_path=str(pair_file)),
                matching_options=match,
                verification_options=verify,
                device=pcm.Device.cpu,
            )
        with pcm.Database.open(db_file) as db:
            ids = [db.read_image_with_name(n).image_id for n in aliases]
            index = {image_id: i for i, image_id in enumerate(ids)}
            xy = [db.read_keypoints(i)[:, :2].astype(float) for i in ids]
            pair_ids, geometries = db.read_two_view_geometries()
            pairs = []
            for pid, geometry in sorted(zip(pair_ids, geometries), key=lambda item: item[0]):
                i, j = pcm.pair_id_to_image_pair(pid)
                pairs.append((index[i], index[j], geometry.inlier_matches))
    return xy, merge_tracks(pairs, min(count, 3))


def rays(uv, k):
    return np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(k).T


def transform_pixels(uv, matrix):
    return uv @ matrix[:2, :2].T + matrix[:2, 2]


def inside(uv, width, height):
    return ((uv >= 0) & (uv <= [width - 1, height - 1])).all(axis=1)


def sample(array, uv):
    x, y = uv.clip([0, 0], [array.shape[1] - 1, array.shape[0] - 1]).T
    i, j = x.astype(int), y.astype(int)
    a, b = x - i, y - j
    ni, nj = (i + 1).clip(max=array.shape[1] - 1), (j + 1).clip(max=array.shape[0] - 1)
    return (1 - b) * ((1 - a) * array[j, i] + a * array[j, ni]) + b * (
        (1 - a) * array[nj, i] + a * array[nj, ni]
    )


def gray_image(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L"))


def add_landmark(rec, xyz, observations, colors):
    track = pcm.Track([pcm.TrackElement(i + 1, j) for i, j in observations])
    gray = np.median([colors[i][j] for i, j in observations]).round()
    rec.add_point3D(xyz, track, np.full(3, gray, dtype=np.uint8))


def adjust(rec, focal, loss, width):
    if not rec.num_points3D():
        return
    options = pcm.BundleAdjustmentOptions()
    options.refine_focal_length = focal
    options.refine_principal_point = options.refine_extra_params = options.refine_sensor_from_rig = False
    options.ceres.loss_function_type = loss
    options.ceres.loss_function_scale = width
    options.ceres.solver_options.max_num_iterations = 60
    options.ceres.solver_options.num_threads = 4
    options.print_summary = False
    cfg = pcm.BundleAdjustmentConfig()
    for i in sorted(rec.reg_image_ids()):
        cfg.add_image(i)
        if rec.image(i).num_points3D < 6:
            cfg.set_constant_rig_from_world_pose(rec.image(i).frame_id)
    cfg.fix_gauge(pcm.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
    summary = pcm.create_default_bundle_adjuster(options, cfg, rec).solve()
    if not summary.is_solution_usable():
        raise RuntimeError(summary.brief_report())


def triangulate_edges(rec, tracks, xy, colors):
    k = rec.camera(1).calibration_matrix()
    matrices = [k @ rec.image(i).cam_from_world().matrix() for i in range(1, len(xy) + 1)]
    for track in tracks:
        equations = []
        for v, j in track:
            p = matrices[v]
            u = xy[v][j]
            equations.extend((u[:, None] * p[2] - p[:2]))
        h = np.linalg.svd(equations, full_matrices=False)[2][-1]
        if abs(h[3]) > 1e-12:
            add_landmark(rec, h[:3] / h[3], track, colors)


def reconstruct(images, cameras, depth, prior=None):
    names = cameras["names"].tolist()
    width, height = cameras["sizes"][0]
    if not np.all(cameras["sizes"] == [width, height]):
        raise ValueError("Shared-camera BA requires native IR frames of the same size")
    native = np.median(cameras["K_original"], axis=0)
    native[:2, 2] += 0.5
    xy, tracks = features(images, names, native)
    camera = pcm.Camera(
        camera_id=1, model="PINHOLE", width=width, height=height, params=native[[0, 1, 0, 1], [0, 1, 2, 2]]
    )
    rec = pcm.Reconstruction()
    rec.add_camera_with_trivial_rig(camera)
    seeds, colors = [], []
    for v, name in enumerate(names):
        pose = cameras["w2c"][v]
        image = pcm.Image(name=name, keypoints=xy[v], camera_id=1, image_id=v + 1)
        rec.add_image_with_trivial_frame(image, pcm.Rigid3d(pose[:3].astype(float)))
        uv = transform_pixels(xy[v] - 0.5, cameras["original_to_grid"][v])
        z = sample(depth[v], uv)
        xyz = (z[:, None] * rays(uv, cameras["K"][v]) - pose[:3, 3]) @ pose[:3, :3]
        xyz[~(inside(uv, depth.shape[2], depth.shape[1]) & (z > 0))] = np.nan
        seeds.append(xyz)
        colors.append(sample(gray_image(images / name), xy[v] - 0.5))
    edges = []
    for track in tracks:
        estimates = np.array([seeds[v][j] for v, j in track])
        valid = estimates[np.isfinite(estimates).all(axis=1)]
        if len(valid):
            add_landmark(rec, np.median(valid, axis=0), track, colors)
        else:
            edges.append(track)
    manager = pcm.ObservationManager(rec)
    adjust(rec, False, pcm.LossFunctionType.CAUCHY, 5.0)
    manager.filter_all_points3D(6.0, 1.0)
    triangulate_edges(rec, edges, xy, colors)
    manager.filter_all_points3D(6.0, 1.0)
    adjust(rec, True, pcm.LossFunctionType.HUBER, 2.0)
    manager.filter_all_points3D(3.0, 1.0)
    if prior:
        from prior_ba import refine_with_prior

        refine_with_prior(rec, prior, names)
    else:
        pose = rec.image(1).cam_from_world()
        rec.transform(pcm.Sim3d(1.0, pose.rotation, pose.translation))
    rec.update_point_3d_errors()
    print(
        f"BA: {rec.num_reg_images()} cameras, {rec.num_points3D()} measured landmarks, "
        f"{rec.compute_num_observations()} observations, mean reprojection {rec.compute_mean_reprojection_error():.3f} px"
    )
    return rec
