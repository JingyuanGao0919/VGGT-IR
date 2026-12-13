import numpy as np
import pycolmap as pcm
from scipy.sparse import bsr_matrix, coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation


def centers(poses):
    return -np.einsum("vji,vj->vi", poses[:, :3, :3], poses[:, :3, 3])


def camera_poses(model, names):
    poses = np.tile(np.eye(4), (len(names), 1, 1))
    poses[:, :3] = [model.find_image_with_name(n).cam_from_world().matrix() for n in names]
    return poses


def align(rec, poses, target):
    src, dst = centers(poses), centers(target)
    x, y = src - src.mean(0), dst - dst.mean(0)
    if np.linalg.matrix_rank(x) >= 2:
        u, singular, vt = np.linalg.svd(y.T @ x)
        signs = np.array([1.0, 1.0, np.linalg.det(u @ vt)])
        rotation = (u * signs) @ vt
        scale = (singular * signs).sum() / (x * x).sum()
    else:
        relative = target[:, :3, :3].transpose(0, 2, 1) @ poses[:, :3, :3]
        rotation = Rotation.from_matrix(relative).mean().as_matrix()
        scale = np.linalg.norm(y) / np.linalg.norm(x) if np.linalg.norm(x) else 1.0
    translation = dst.mean(0) - scale * rotation @ src.mean(0)
    rec.transform(pcm.Sim3d(scale, pcm.Rotation3d(rotation), translation))


def cross_matrix(vec):
    x, y, z = vec.T
    zero = np.zeros_like(x)
    return np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=1).reshape(-1, 3, 3)


def schur_update(J, residual, camera_count, point_count):
    # Each track touches one 3D point. Eliminate its 3x3 block before solving for cameras.
    normal = (J.T @ J).tocsr()
    normal = normal + diags(1e-5 * (1 + normal.diagonal()))
    rhs = -(J.T @ residual)
    camera = np.r_[np.arange(6 * camera_count), np.arange(normal.shape[0] - 4, normal.shape[0])]
    point = slice(6 * camera_count, 6 * camera_count + 3 * point_count)
    blocks = normal[point, point].tobsr(blocksize=(3, 3))
    inv = bsr_matrix((np.linalg.inv(blocks.data), blocks.indices, blocks.indptr), shape=blocks.shape)
    cross = normal[camera, point]
    reduced = cross @ inv
    lhs = normal[camera][:, camera] - reduced @ cross.T
    dx = np.empty_like(rhs)
    dx[camera] = spsolve(lhs.tocsc(), rhs[camera] - reduced @ rhs[point])
    dx[point] = inv @ (rhs[point] - cross.T @ dx[camera])
    return dx


def adjust_to_prior(rec, ref, ref_k, polish=False, *, predicted=False):
    ids = sorted(rec.reg_image_ids())
    poses = camera_poses(rec, [rec.image(i).name for i in ids])
    if not rec.num_points3D():
        for i, pose in zip(ids, ref):
            rec.frame(rec.image(i).frame_id).rig_from_world = pcm.Rigid3d(pose[:3])
        rec.camera(1).params = ref_k
        return
    ref_c = centers(ref)
    radius = np.median(np.linalg.norm(ref_c - np.median(ref_c, axis=0), axis=1))
    origin = ref_c.mean(0)
    ref_c = (ref_c - origin) / radius
    ref_r = ref[:, :3, :3]
    pids = sorted(rec.points3D)
    xyz = np.array([rec.point3D(i).xyz for i in pids])
    xyz = (xyz - origin) / radius
    cam = next(iter(rec.cameras.values()))
    camvars = np.r_[np.log(cam.params[:2]), cam.params[2:]]
    target = np.r_[np.log(ref_k[:2]), ref_k[2:]]
    state = (poses[:, :3, :3], (centers(poses) - origin) / radius, xyz, camvars)
    obs, views, point = [], [], []
    view_id = {v: i for i, v in enumerate(ids)}
    for j, pid in enumerate(pids):
        for el in rec.point3D(pid).track.elements:
            obs.append(rec.image(el.image_id).point2D(el.point2D_idx).xy.copy())
            views.append(view_id[el.image_id])
            point.append(j)
    obs, v, p = np.array(obs), np.array(views), np.array(point)
    nc, np3, n = len(ids), len(xyz), len(obs)
    nvar = 6 * nc + 3 * np3 + 4
    # Sigmas for orientation (radians), center (trajectory radii), focal (log), principal point (pixels).
    rot_sigma, center_sigma = np.deg2rad(0.1), 0.002
    intrinsic_sigma = np.array([0.002, 0.002, 0.5, 0.5])
    if predicted:
        rot_sigma, center_sigma = np.deg2rad(1.5), 0.05
        intrinsic_sigma = np.array([0.08, 0.08, 0.5, 0.5])
    elif polish:
        rot_sigma, center_sigma = np.deg2rad(0.035), 0.0007
        intrinsic_sigma = np.array([0.0005, 0.0005, 0.15, 0.15])
    camera_sd = np.tile(np.r_[np.repeat(rot_sigma, 3), np.repeat(center_sigma, 3)], nc)
    prior_sd = np.r_[camera_sd, intrinsic_sigma]
    prior_cols = np.r_[np.arange(6 * nc), np.arange(nvar - 4, nvar)]
    obscols = np.column_stack(
        [
            6 * v[:, None] + np.arange(6),
            6 * nc + 3 * p[:, None] + np.arange(3),
            np.broadcast_to(np.arange(nvar - 4, nvar), (n, 4)),
        ]
    )
    cols = np.r_[np.repeat(obscols[:, None, :], 2, axis=1).ravel(), prior_cols]
    rows = np.r_[np.repeat(np.arange(2 * n), 13), 2 * n + np.arange(len(prior_cols))]
    nres = 2 * n + len(prior_cols)

    cauchy_variance = 3.0**2

    def evaluate(state, jac=False):
        rot, ctr, xyz, k = state
        f = np.exp(k[:2])
        rv = rot[v]
        local = np.einsum("nij,nj->ni", rv, xyz[p] - ctr[v])
        z = local[:, 2].clip(1e-6)
        rays = local[:, :2] / z[:, None]
        residual = rays * f + k[2:] - obs
        sq = np.sum(residual**2, axis=1)
        weight = 1.0 / np.sqrt(1.0 + sq / cauchy_variance)
        angle = Rotation.from_matrix(rot @ ref_r.transpose(0, 2, 1)).as_rotvec()
        prior = np.r_[np.column_stack([angle, ctr - ref_c]).ravel(), k - target] / prior_sd
        cost = (cauchy_variance * np.log1p(sq / cauchy_variance)).sum() + prior @ prior
        if not jac:
            return cost
        proj = np.zeros((n, 2, 3))
        proj[:, 0, 0], proj[:, 1, 1] = f[0] / z, f[1] / z
        proj[:, :, 2] = -rays * f / z[:, None]
        xyz_jac = proj @ rv
        k_jac = np.zeros((n, 2, 4))
        k_jac[:, 0, 0], k_jac[:, 1, 1] = (rays * f).T
        k_jac[:, 0, 2] = k_jac[:, 1, 3] = 1.0
        block = np.concatenate([-proj @ cross_matrix(local), -xyz_jac, xyz_jac, k_jac], axis=2)
        vals = np.r_[(weight[:, None, None] * block).ravel(), 1 / prior_sd]
        J = coo_matrix((vals, (rows, cols)), shape=(nres, nvar)).tocsr()
        J.eliminate_zeros()
        return cost, J, np.r_[(weight[:, None] * residual).ravel(), prior]

    history = [float(evaluate(state))]
    for _ in range(20):
        cost, J, resid = evaluate(state, True)
        dx = schur_update(J, resid, nc, np3)
        rot, ctr, xyz, k = state
        cam_step = dx[: 6 * nc].reshape(nc, 6)
        for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625):
            update = Rotation.from_rotvec(fraction * cam_step[:, :3]).as_matrix()
            candidate = (
                update @ rot,
                ctr + fraction * cam_step[:, 3:],
                xyz + fraction * dx[6 * nc : -4].reshape(np3, 3),
                k + fraction * dx[-4:],
            )
            value = evaluate(candidate)
            if value < cost:
                state = candidate
                history.append(float(value))
                break
        else:
            break
        if (cost - value) / max(cost, 1.0) < 1e-5:
            break
    rot, ctr, xyz, k = state
    c = radius * ctr + origin
    t = -np.einsum("nij,nj->ni", rot, c)
    for j, i in enumerate(ids):
        rec.frame(rec.image(i).frame_id).rig_from_world = pcm.Rigid3d(np.column_stack([rot[j], t[j]]))
    for pid, position in zip(pids, radius * xyz + origin):
        rec.point3D(pid).xyz = position
    cam.params = np.r_[np.exp(k[:2]), k[2:]]
    pcm.ObservationManager(rec).filter_all_points3D(3.0, 1.0)
    rec.update_point_3d_errors()


def refine_with_prior(rec, path, names):
    prior = pcm.Reconstruction(path)
    target = camera_poses(prior, names)
    intrinsics = [prior.camera(prior.find_image_with_name(n).camera_id).calibration_matrix() for n in names]
    k = np.median(intrinsics, axis=0)
    params = k[[0, 1, 0, 1], [0, 1, 2, 2]]
    align(rec, camera_poses(rec, names), target)
    for polish in (False, True):
        adjust_to_prior(rec, target, params, polish)
