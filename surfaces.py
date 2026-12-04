import cv2
import numpy as np
import pycolmap as pcm
from scipy.spatial import cKDTree

from bundle import gray_image, inside, rays, sample, transform_pixels


def warp(image, xy):
    return cv2.remap(image, np.ascontiguousarray(xy, dtype=np.float32), None, cv2.INTER_LINEAR)


def project(xyz, pose, intrinsic):
    cam = xyz @ pose[:3, :3].T + pose[:3, 3]
    uv = cam[..., :2] / cam[..., 2:].clip(1e-8) * intrinsic[[0, 1], [0, 1]] + intrinsic[:2, 2]
    return uv, cam[..., 2]


def normalized(gray):
    data = gray.astype(np.float32)
    mean = cv2.blur(data, (9, 9))
    variance = np.maximum(cv2.blur(data**2, (9, 9)) - mean**2, 0.0)
    return (data - mean) / np.sqrt(variance + 12.0)


def depth_guides(rec, views, cameras, depth, pixels, poses):
    grid_shape = pixels.shape[:-1]
    query = pixels.reshape(-1, 2)
    raw, calibrated, scales = [], [], []
    for v, pose in zip(views, poses):
        affine = cameras["original_to_grid"][v]
        uv = transform_pixels(query - 0.5, affine)
        base = sample(depth[v], uv)
        raw.append(base)
        image = rec.image(int(v) + 1)
        obs = [p for p in image.points2D if p.has_point3D()]
        scales.append(np.nan)
        calibrated.append(None)
        if not obs:
            continue
        xy = np.array([p.xy for p in obs])
        xyz = np.array([rec.point3D(p.point3D_id).xyz for p in obs])
        z = xyz @ pose[2, :3] + pose[2, 3]
        grid = transform_pixels(xy - 0.5, affine)
        predicted = sample(depth[v], grid)
        good = inside(grid, depth.shape[2], depth.shape[1]) & (z > 0) & (predicted > 0)
        if not good.any():
            continue
        observed = xy[good]
        correction = np.log(z[good] / predicted[good])
        scales[-1] = np.median(correction)
        count = min(8, len(observed))
        distance, index = cKDTree(observed).query(query, k=list(range(1, count + 1)))
        weights = (8 + distance) ** -2
        local = (weights * correction[index]).sum(axis=1) / weights.sum(axis=1)
        support = np.exp(-distance[:, 0] / (0.15 * min(cameras["sizes"][v])))
        estimate = base * np.exp(support * local + (1 - support) * scales[-1])
        outside = ~inside(uv, depth.shape[2], depth.shape[1])
        if outside.any():
            positive = z > 0
            tree = cKDTree(xy[positive])
            d, j = tree.query(query[outside], k=list(range(1, min(8, positive.sum()) + 1)))
            weights = (8 + d) ** -2
            estimate[outside] = (weights * z[positive][j]).sum(axis=1) / weights.sum(axis=1)
        calibrated[-1] = estimate
    valid = np.flatnonzero(np.isfinite(scales))
    if len(valid):
        scale = np.exp(np.interp(views, views[valid], np.asarray(scales)[valid]))
    else:
        original = np.linalg.inv(cameras["w2c"][views])[:, :3, 3]
        current = np.linalg.inv(poses)[:, :3, 3]
        baseline = np.linalg.norm(original - original.mean(0))
        factor = np.linalg.norm(current - current.mean(0)) / baseline if baseline else 1.0
        scale = np.full(len(views), factor)
    return [
        (z if z is not None else base * factor).reshape(grid_shape).astype(np.float32)
        for z, base, factor in zip(calibrated, raw, scale)
    ]


def support_views(poses, guide):
    centers = np.linalg.inv(poses)[:, :3, 3]
    ids = np.arange(len(poses))
    neighbors = []
    for i, pose in enumerate(poses):
        delta = (centers - centers[i]) @ pose[:3, :3].T
        baseline = np.linalg.norm(delta[:, :2], axis=1) / np.median(guide[i])
        aligned = poses[:, 2, :3] @ pose[2, :3] > 0.8
        nearby = (abs(ids - i) <= 12) & aligned
        chosen = []
        for direction in (-1, 1):
            pool = ids[nearby & ((ids - i) * direction > 0)]
            for target in (0.025, 0.065):
                if len(pool):
                    j = pool[np.argmin(abs(baseline[pool] - target))]
                    chosen.append(j)
                    pool = pool[pool != j]
        if len(chosen) < 2:
            chosen.extend(j for j in np.argsort(abs(ids - i))[1:4] if j not in chosen)
        neighbors.append(chosen)
    return neighbors


def sweep(guide, images, intrinsic, poses, ray, scale, neighbors):
    factors = np.exp(np.linspace(-0.72, 0.72, 33)).astype(np.float32)
    maps, costs, ambiguities = [], [], []
    for i, adjacent in enumerate(neighbors):
        relative = poses[adjacent] @ np.linalg.inv(poses[i])
        directions = [ray @ p[:3, :3].T.astype(np.float32) for p in relative]
        photo = []
        for factor in factors:
            z = guide[i] * factor
            errors = []
            for j, direction, pose in zip(adjacent, directions, relative):
                cam = direction * z[..., None] + pose[:3, 3].astype(np.float32)
                uv = cam[..., :2] / cam[..., 2:].clip(1e-6) * intrinsic[[0, 1], [0, 1]] + intrinsic[:2, 2]
                grid = uv * scale - 0.5
                err = cv2.blur(np.minimum(abs(images[i] - warp(images[j], grid)), 2.5), (3, 3))
                valid = (cam[..., 2] > 0) & ((grid >= 1) & (grid < np.array(err.shape[::-1]) - 2)).all(-1)
                errors.append(np.where(valid, err, 3.0))
            count = min(len(errors), 2)
            photo.append(np.partition(errors, count - 1, axis=0)[:count].mean(0))
        photo = np.stack(photo)
        data = photo + 0.035 * np.abs(np.log(factors))[:, None, None]
        idx = data.argmin(0)
        y, x = np.indices(idx.shape)
        mid = data[idx, y, x]
        lo, hi = data[(idx - 1).clip(0), y, x], data[(idx + 1).clip(max=len(data) - 1), y, x]
        shift = ((lo - hi) / np.maximum(2 * (lo + hi - 2 * mid), 1e-5)).clip(-0.5, 0.5)
        shift[(idx == 0) | (idx == len(data) - 1)] = 0
        maps.append(guide[i] * factors[idx] * np.exp(shift * np.log(factors[1] / factors[0])))
        costs.append(mid)
        ambiguities.append((photo <= photo.min(0) + 0.01).sum(0))
    return maps, costs, ambiguities


def add_surfaces(rec, images, cameras, depth, confidence):
    names = cameras["names"]
    stride = 4 if len(names) >= 12 else 1
    views = np.unique(np.r_[np.arange(0, len(names), stride), len(names) - 1])
    poses = np.tile(np.eye(4), (len(views), 1, 1))
    poses[:, :3] = [rec.image(int(i) + 1).cam_from_world().matrix() for i in views]
    centers = np.linalg.inv(poses)[:, :3, 3]
    native = rec.camera(1).calibration_matrix()
    width, height = cameras["sizes"][0]
    sw, sh = round(width / 4), round(height / 4)
    scale = np.array([sw / width, sh / height])
    y, x = np.indices((sh, sw))
    pixels = (np.stack((x, y), -1) + 0.5) / scale
    ray = rays(pixels.reshape(-1, 2), native).reshape(sh, sw, 3).astype(np.float32)
    gray = [
        cv2.resize(gray_image(images / names[v]), (sw, sh), interpolation=cv2.INTER_AREA) for v in views
    ]
    guide = depth_guides(rec, views, cameras, depth, pixels, poses)
    neighbors = support_views(poses, guide)
    maps, costs, ambiguity = sweep(guide, list(map(normalized, gray)), native, poses, ray, scale, neighbors)
    clouds, values, owners, locations, quality, footprints = [], [], [], [], [], []
    for i, adjacent in enumerate(neighbors):
        pose = poses[i]
        xyz = (ray * maps[i][..., None] - pose[:3, 3]) @ pose[:3, :3]
        votes = np.zeros((sh, sw), int)
        depth_sum, color_sum = maps[i].astype(float), gray[i].astype(float)
        for j in adjacent:
            uv, z = project(xyz, poses[j], native)
            pos = uv * scale - 0.5
            other_z = warp(maps[j], pos)
            close = (z > 0) & (abs(other_z - z) < 0.045 * z)
            back = centers[j] + (xyz - centers[j]) * (other_z / z.clip(1e-8))[..., None]
            back_uv, back_z = project(back, pose, native)
            good = close & (back_z > 0) & (np.linalg.norm(back_uv - pixels, axis=-1) < 1.0)
            votes += good
            depth_sum += np.where(good, back_z, 0.0)
            color_sum += good * warp(gray[j], pos)
        fused = depth_sum / (1 + votes)
        mask = (votes >= min(2, len(adjacent))) & (costs[i] < 0.55) & (ambiguity[i] <= 4)
        gy, gx = np.gradient(gray[i].astype(float))
        strength = (1 + np.minimum(2, np.hypot(gx, gy) / 16)) * votes / (0.16 + costs[i])
        clouds.append((ray[mask] * fused[mask, None] - pose[:3, 3]) @ pose[:3, :3])
        footprints.append(fused[mask] / native[0, 0])
        values.append((color_sum / (1 + votes))[mask])
        quality.append(strength[mask])
        owners.append(np.full(mask.sum(), views[i]))
        locations.append(pixels[mask])
    if not any(len(c) for c in clouds) and not rec.num_points3D():
        print("No verified landmarks or stereo samples; seeding from high-confidence VGGT-IR depths.")
        for i, v in enumerate(views):
            grid = transform_pixels(pixels.reshape(-1, 2) - 0.5, cameras["original_to_grid"][v])
            score = sample(confidence[v], grid).reshape(sh, sw)
            valid = inside(grid, depth.shape[2], depth.shape[1]).reshape(sh, sw) & (guide[i] > 0)
            mask = valid & (score >= np.median(score[valid]))
            z = guide[i][mask]
            clouds.append((ray[mask] * z[:, None] - poses[i, :3, 3]) @ poses[i, :3, :3])
            footprints.append(z / native[0, 0])
            values.append(gray[i][mask])
            quality.append(score[mask])
            owners.append(np.full(mask.sum(), v))
            locations.append(pixels[mask])
    xyz = np.concatenate(clouds)
    if not len(xyz):
        return 0
    voxel = 2 * width / sw * np.median(np.concatenate(footprints))
    order = np.argsort(-np.concatenate(quality), kind="stable")
    _, first = np.unique(np.floor(xyz[order] / voxel).astype(np.int64), axis=0, return_index=True)
    keep = order[np.sort(first)]
    if rec.num_points3D():
        tracks = np.stack([p.xyz for p in rec.points3D.values()])
        distance, _ = cKDTree(tracks).query(xyz[keep])
        keep = keep[distance > voxel / 2]
    uv, owners = np.concatenate(locations), np.concatenate(owners)
    gray = np.rint(np.concatenate(values)).astype(np.uint8)
    for index in keep:
        im = rec.image(int(owners[index]) + 1)
        key = im.num_points2D()
        im.points2D.append(pcm.Point2D(uv[index]))
        rec.add_point3D(
            xyz[index],
            pcm.Track([pcm.TrackElement(im.image_id, key)]),
            np.full(3, gray[index], dtype=np.uint8),
        )
    return len(keep)
