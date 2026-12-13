"""Initialize 3D Gaussians from registered thermal and RGB views."""

import argparse
from pathlib import Path
from shutil import copy2

import cv2
import numpy as np
import pycolmap as pcm
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from bundle import inside, rays, reconstruct, sample, transform_pixels
from export import write_ply
from prior_ba import adjust_to_prior, align, camera_poses


def geometry(args, meta, depth, rgb):
    images = args.out / "images"
    images.mkdir(parents=True, exist_ok=True)
    for name in meta["names"]:
        copy2(rgb[Path(name).stem], images / name)
    if args.sparse:
        return pcm.Reconstruction(args.sparse)
    meta["K_original"] = np.linalg.solve(meta["original_to_grid"], meta["K"])
    rec = reconstruct(images, meta, depth)
    ref = meta["w2c"].astype(float)
    native = np.median(meta["K_original"], axis=0)
    native[:2, 2] += 0.5
    align(rec, camera_poses(rec, meta["names"]), ref)
    adjust_to_prior(rec, ref, native[[0, 1, 0, 1], [0, 1, 2, 2]], predicted=True)
    return rec


def align_depth(view, rec, pose, affine, raw, pixels, fallback):
    uv = transform_pixels(pixels.reshape(-1, 2) - 0.5, affine)
    base = sample(raw, uv)
    mask = ~inside(uv, raw.shape[1], raw.shape[0]) | (base <= 0)
    anchors = [p for p in view.points2D if p.has_point3D()]
    xy = np.array([p.xy for p in anchors]).reshape(-1, 2)
    xyz = np.array([rec.point3D(p.point3D_id).xyz for p in anchors]).reshape(-1, 3)
    z = xyz @ pose[2, :3] + pose[2, 3]
    grid = transform_pixels(xy - 0.5, affine)
    pred = sample(raw, grid)
    ok = inside(grid, raw.shape[1], raw.shape[0]) & (z > 0) & (pred > 0)
    if ok.any():
        correction = np.log(z[ok] / pred[ok])
        residual = abs(correction - np.median(correction))
        good = residual < max(0.10, 3.5 * np.median(residual))
        tree = cKDTree(xy[ok][good])
        d, ix = tree.query(pixels.reshape(-1, 2), k=list(range(1, min(tree.n, 8) + 1)))
        weights = (6 + d) ** -2
        local = (weights * correction[good][ix]).sum(1) / weights.sum(1)
        support = np.exp(-d[:, 0] / (0.15 * min(pixels.shape[:2]) * 2))
        factor = np.exp(support * local + (1 - support) * np.median(correction))
    else:
        factor = fallback
    return (base * factor).reshape(pixels.shape[:2]).astype("f4"), mask.reshape(pixels.shape[:2])


def context(args, meta, depth, rec, rgb):
    images = {im.name: im for im in rec.images.values()}
    views = [images[n] for n in meta["names"]]
    k = rec.camera(views[0].camera_id).calibration_matrix()
    poses = np.stack([im.cam_from_world().matrix() for im in views])
    centers = -np.einsum("vji,vj->vi", poses[:, :, :3], poses[:, :, 3])
    initial = np.linalg.inv(meta["w2c"])[:, :3, 3]
    fallback = np.linalg.norm(centers - centers.mean(0)) / np.linalg.norm(initial - initial.mean(0)).clip(
        1e-8
    )
    width, height = meta["sizes"][0] // 2
    y, x = np.indices((height, width))
    pixels = (np.stack((x, y), axis=-1) + 0.5) * 2
    ray = rays(pixels.reshape(-1, 2), k).reshape(height, width, 3).astype("f4")
    depths, masks, colors = [], [], []
    for im, p, a, raw in zip(views, poses, meta["original_to_grid"], depth):
        z, invalid = align_depth(im, rec, p, a, raw, pixels, fallback)
        depths.append(z)
        masks.append(invalid)
        pair = [args.ir / im.name, rgb[Path(im.name).stem]]
        signals = [
            cv2.resize(cv2.imread(str(path)), (width, height), interpolation=cv2.INTER_AREA) for path in pair
        ]
        colors.append(np.dstack(signals).astype("f4") / 255)
    scale = np.median(np.asarray(depths)[~np.asarray(masks)])
    return dict(
        poses=poses, centers=centers, ray=ray, depths=depths, masks=masks, k=k, colors=colors, scale=scale
    )


def patches(ctx, spacing=7):
    centers = cKDTree(ctx["centers"])
    points = []
    normals = []
    weights = []
    cells = []
    frames = []
    scene_pitch = spacing * ctx["scale"] / ctx["k"][0, 0]
    for j, (z, mask, pose) in enumerate(zip(ctx["depths"], ctx["masks"], ctx["poses"])):
        world = (ctx["ray"] * z[:, :, None] - pose[:, 3]) @ pose[:, :3]
        tx, ty = np.gradient(world, axis=1), np.gradient(world, axis=0)
        n = np.cross(tx, ty)
        n /= np.linalg.norm(n, axis=2, keepdims=True).clip(1.0e-9)
        delta = ctx["centers"][j] - world
        distance = np.linalg.norm(delta, axis=2)
        cosine = (n * delta).sum(2) / distance.clip(1.0e-8)
        n *= np.sign(cosine)[:, :, None]
        rough = np.maximum(abs(np.gradient(z, axis=0)), abs(np.gradient(z, axis=1))) / z.clip(1.0e-8)
        keep = (~mask) & (abs(cosine) > 0.16) & (rough < 0.04) & (z > 0)
        take = keep[::2, ::2]
        p = world[::2, ::2][take]
        dist = centers.query(p)[0]
        level = np.rint(2 * np.log2((dist / ctx["scale"]).clip(0.25, 4))).astype(int)
        pitch = scene_pitch * 2 ** (0.5 * level)
        cells.append(np.column_stack((level, np.floor(p / pitch[:, None]).astype(int))))
        points.append(p)
        normals.append(n[::2, ::2][take])
        weights.append(abs(cosine[::2, ::2][take]) ** 2)
        frames.append(np.full(len(p), j, int))
    p, n, w, keys, v = map(np.concatenate, (points, normals, weights, cells, frames))
    key, ix = np.unique(keys, axis=0, return_inverse=True)
    size = len(key)
    pair, cnt = np.unique(np.column_stack((ix, v)), axis=0, return_inverse=True)
    w = w / np.bincount(cnt)[cnt]
    mass = np.bincount(ix, weights=w).clip(1.0e-8)

    def avg(s):
        return np.bincount(ix, weights=w * s, minlength=size) / mass

    xyz = np.stack([avg(axis) for axis in p.T], axis=1)
    matrix = np.stack([avg(n[:, i] * n[:, j]) for i in range(3) for j in range(3)], 1).reshape(-1, 3, 3)
    distance = ((p - xyz[ix]) * n).sum(1)
    rhs = np.stack([avg(distance * axis) for axis in n.T], 1)
    eig, vec = np.linalg.eigh(matrix)
    width = scene_pitch * 2 ** (0.5 * key[:, 0])
    delta = np.linalg.solve(matrix + 0.12 * np.eye(3), rhs[:, :, None])[:, :, 0]
    xyz += delta * np.minimum(1.0, 0.4 * width / np.linalg.norm(delta, axis=1).clip(1.0e-9))[:, None]
    normal = vec[:, :, -1]
    orient = np.stack([avg(axis) for axis in n.T], 1)
    normal *= np.where((orient * normal).sum(1) > 0, 1.0, -1.0)[:, None]
    observed = np.bincount(pair[:, 0], minlength=size)
    use = (observed >= 2) & (eig[:, -1] > 0.72)
    normal = normal[use]
    u = np.cross(normal, np.eye(3)[np.argmin(abs(normal), axis=1)])
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    basis = np.stack((u, np.cross(normal, u), normal), axis=2)
    return xyz[use].astype("f4"), width[use].astype("f4"), basis


def observations(ctx, xyz, normals):
    records = []
    h, w = ctx["ray"].shape[:2]
    k = ctx["k"]
    for j, p in enumerate(ctx["poses"]):
        cam = xyz @ p[:, :3].T + p[:, 3]
        uv = (cam[:, :2] / cam[:, 2:].clip(1e-8) * k[[0, 1], [0, 1]] + k[:2, 2]) * 0.5 - 0.5
        ids = np.flatnonzero((cam[:, 2] > 0) & ((uv > 1) & (uv < [w - 2, h - 2])).all(1))
        x, y = np.rint(uv[ids]).astype(int).T
        err = abs(cam[ids, 2] / ctx["depths"][j][y, x].clip(1e-8) - 1)
        good = (err < 0.045) & ~ctx["masks"][j][y, x]
        ids = ids[good]
        x, y = np.floor(uv[ids]).astype(int).T
        u, v = (uv[ids] - np.floor(uv[ids])).T[:, :, None]
        image = ctx["colors"][j]
        val = (1 - v) * ((1 - u) * image[y, x] + u * image[y, x + 1]) + v * (
            (1 - u) * image[y + 1, x] + u * image[y + 1, x + 1]
        )
        direction = ctx["centers"][j] - xyz[ids]
        dist = np.linalg.norm(direction, axis=1)
        direction /= dist[:, None]
        dx, dy, dz = direction.T
        angular = 0.48860251 * np.stack((dy, -dz, dx), axis=1)
        signals = np.column_stack((val[:, 5:2:-1], val[:, :3] @ [0.114, 0.587, 0.299]))
        cosine = (direction * normals[ids]).sum(1)
        weight = np.clip(cosine * ctx["scale"] / dist, 0.05, 3) / (1 + (err[good] / 0.025) ** 2)
        records.append((ids, angular, signals, weight))
    return records


def fit(records, xyz, pitch, normals):
    size = len(xyz)
    mean, direction = np.zeros((size, 4)), np.zeros((size, 3))
    mass, count = np.zeros(size), np.zeros(size, int)
    for ids, ang, signal, w in records:
        mass[ids] += w
        count[ids] += 1
        mean[ids] += signal * w[:, None]
        direction[ids] += ang * w[:, None]
    mean /= mass.clip(1e-8)[:, None]
    direction /= mass.clip(1e-8)[:, None]
    lhs, rhs = np.zeros((size, 3, 3)), np.zeros((size, 3, 4))
    for ids, ang, signal, w in records:
        a, y = ang - direction[ids], signal - mean[ids]
        w = w / (1 + (np.linalg.norm(y[:, :3], axis=1) / 0.15) ** 2)
        lhs[ids] += a[:, :, None] * a[:, None, :] * w[:, None, None]
        rhs[ids] += a[:, :, None] * y[:, None, :] * w[:, None, None]
    dist, near = cKDTree(xyz).query(xyz, k=list(range(1, min(12, size) + 1)))
    weight = np.exp(
        -(dist**2) / (2 * (pitch[:, None] * 2.1) ** 2)
        - ((mean[near, :3] - mean[:, None, :3]) ** 2).mean(2) / (2 * 0.055**2)
    )
    weight *= np.maximum(0, (normals[:, None] * normals[near]).sum(2)) ** 4
    matrix = np.einsum("nk,nkij->nij", weight, lhs[near])
    matrix += (0.025 + 0.008 * (weight * mass[near]).sum(1))[:, None, None] * np.eye(3)
    coeff = np.linalg.solve(matrix, np.einsum("nk,nkij->nij", weight, rhs[near]))
    perpendicular = np.linalg.solve(matrix, direction[:, :, None])[:, :, 0]
    bias = np.einsum("ni,nic->nc", direction, coeff)
    coeff -= (
        perpendicular[:, :, None]
        * bias[:, None, :]
        / (direction * perpendicular).sum(1).clip(1e-10)[:, None, None]
    )
    coeff /= np.maximum(1, np.abs(coeff).max(axis=1, keepdims=True) / 0.65)
    return mean, coeff, count


def sparse_attributes(rec, args, names, rgb):
    order = sorted(rec.points3D)
    index = {n: i for i, n in enumerate(order)}
    views = {im.name: im for im in rec.images.values()}
    samples, indices, backgrounds = [], [], []
    for name in names:
        obs = [p for p in views[name].points2D if p.has_point3D()]
        xy = np.array([p.xy for p in obs]).reshape(-1, 2)
        color = cv2.imread(str(rgb[Path(name).stem]))[:, :, ::-1]
        thermal = cv2.imread(str(args.ir / name), cv2.IMREAD_GRAYSCALE)
        backgrounds.append(thermal.mean() / 255)
        visible = ((xy >= 0) & (xy < thermal.shape[::-1])).all(1)
        x, y = xy[visible].astype(int).T
        samples.append(np.column_stack((color[y, x], thermal[y, x])))
        indices.extend(index[obs[i].point3D_id] for i in np.flatnonzero(visible))
    indices = np.array(indices, dtype=int)
    samples = np.concatenate(samples)
    count = np.bincount(indices, minlength=len(order))
    source = np.full(len(order), np.mean(backgrounds))
    sort = np.argsort(indices)
    for length in np.unique(count[count > 0]):
        ids = np.flatnonzero(count == length)
        end = count.cumsum()[ids]
        gathered = samples[sort[end[:, None] - np.arange(1, length + 1)]]
        med = np.median(gathered, axis=1)
        for i, c in zip(ids, med[:, :3]):
            rec.point3D(order[i]).color = c.round().astype("u1")
        source[ids] += min(1, length / 3) * (med[:, 3] / 255 - source[ids])
    return np.array([rec.point3D(i).xyz for i in order]).reshape(-1, 3), source


def save(args, rec, tracks, base_source, xyz, width, frames, mean, coeff):
    sparse = args.out / "sparse/0"
    sparse.mkdir(parents=True, exist_ok=True)
    colors = np.rint(255 * mean[:, :3].clip(0, 1)).astype("u1")
    for p, color in zip(xyz, colors):
        rec.add_point3D(p, pcm.Track(), color)
    rec.write(sparse)
    write_ply(rec, sparse / "points3D.ply")
    n = len(tracks)
    cloud = np.vstack([tracks, xyz])
    dist = cKDTree(cloud).query(tracks, k=4)[0][:, 1:]
    radius = np.sqrt(np.mean(dist**2, axis=1).clip(1e-7))
    shape = np.vstack((np.repeat(radius[:, None], 3, axis=1), width[:, None] * [0.78, 0.78, 0.10]))
    rot = np.tile([1.0, 0.0, 0.0, 0.0], (len(cloud), 1))
    if len(frames):
        rot[n:] = Rotation.from_matrix(frames).as_quat()[:, [3, 0, 1, 2]]
    alpha = np.r_[np.full(n, 0.10), np.full(len(xyz), 0.40)]
    np.savez(
        args.out / "surface_gaussians.npz",
        log_scales=np.log(shape).astype("f4"),
        rotation=rot.astype("f4"),
        opacity_logit=np.log(alpha / (1 - alpha))[:, None].astype("f4"),
    )
    rgb_sh = np.zeros((len(cloud), 4, 3), "f4")
    rgb = np.array([rec.point3D(i).color for i in sorted(rec.points3D)])
    rgb_sh[:, 0] = (rgb / 255 - 0.5) / 0.28209479
    rgb_sh[n:, 1:] = coeff[:, :, :3]
    np.save(args.out / "rgb_sh.npy", rgb_sh)
    thermal = ((mean[:, 3] - 0.025) / 0.95).clip(0.01, 1.2)
    np.save(args.out / "thermal_source.npy", np.r_[base_source, thermal].astype("f4"))
    sh = np.zeros((len(cloud), 3), "f4")
    sh[n:] = -coeff[:, :, 3] / (0.95 * (1 - np.exp(-thermal[:, None])))
    np.save(args.out / "thermal_sh.npy", sh.clip(-1.25, 1.25))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ir", "rgb", "pred", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--sparse", type=Path, help="Use calibrated COLMAP cameras and tracks")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with np.load(args.pred / "cameras.npz") as archive:
        meta = dict(archive)
    depth = np.load(args.pred / "depth.npy", mmap_mode="r")
    rgb = {p.stem: p for p in args.rgb.iterdir() if p.is_file()}
    rec = geometry(args, meta, depth, rgb)
    ctx = context(args, meta, depth, rec, rgb)
    tracks, source = sparse_attributes(rec, args, meta["names"], rgb)
    xyz, width, frames = patches(ctx)
    normals = frames[:, :, 2]
    records = observations(ctx, xyz, normals)
    mean, coeff, count = fit(records, xyz, width, normals)
    keep = count >= min(3, len(records))
    save(args, rec, tracks, source, xyz[keep], width[keep], frames[keep], mean[keep], coeff[keep])
    print(f"{rec.num_reg_images()} cameras, {rec.num_points3D()} points in {args.out}")


if __name__ == "__main__":
    main()
