import argparse
from pathlib import Path
import shutil

import numpy as np
import pycolmap as pcm
from plyfile import PlyData, PlyElement

from bundle import reconstruct
from surfaces import add_surfaces


TINSD = Path(__file__).parent / "tinsd"


def copy_images(names, source, target):
    for name in names:
        src, dst = source / name, target / name
        if src.resolve() != dst.resolve():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def write_ply(rec, path):
    points = [rec.point3D(i) for i in sorted(rec.points3D)]
    fields = [(key, "<f4") for key in ("x", "y", "z", "nx", "ny", "nz")]
    fields += [(key, "u1") for key in ("red", "green", "blue")]
    vertices = np.zeros(len(points), dtype=fields)
    for key, xyz in zip("xyz", np.stack([p.xyz for p in points]).T):
        vertices[key] = xyz
    for key, channel in zip(("red", "green", "blue"), np.stack([p.color for p in points]).T):
        vertices[key] = channel
    PlyData([PlyElement.describe(vertices, "vertex")], byte_order="<").write(path)


def main():
    parser = argparse.ArgumentParser(
        description="Export a native-image COLMAP scene and 3DGS initialization."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Refine VGGT-IR cameras and fuse multiview depths")
    build.add_argument("--pred", type=Path, required=True)
    build.add_argument(
        "--prior", type=Path, help="Optional calibrated COLMAP sparse model for the input cameras"
    )
    saved = commands.add_parser("tinsd", help="Use the selected initialization for a TI-NSD scene")
    saved.add_argument(
        "--scene", choices=sorted(p.name for p in TINSD.iterdir() if p.is_dir()), required=True
    )
    for command in (build, saved):
        command.add_argument("--ir", type=Path, required=True, help="Original IR image directory")
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sparse = args.out / "sparse" / "0"
    if args.command == "tinsd":
        src = TINSD / args.scene / "sparse" / "0"
        model = pcm.Reconstruction(src)
        names = sorted(im.name for im in model.images.values())
        if sparse.resolve() != src.resolve():
            shutil.copytree(src, sparse, dirs_exist_ok=True)
    else:
        with np.load(args.pred / "cameras.npz") as archive:
            cameras = dict(archive)
        names = cameras["names"].tolist()
        if len(names) < 2:
            parser.error("Multiview BA requires at least two IR views")
        depth = np.load(args.pred / "depth.npy", mmap_mode="r")
        confidence = np.load(args.pred / "confidence.npy", mmap_mode="r")
        model = reconstruct(args.ir, cameras, depth, args.prior)
        surfaces = add_surfaces(model, args.ir, cameras, depth, confidence)
        sparse.mkdir(parents=True, exist_ok=True)
        model.update_point_3d_errors()
        model.write(sparse)
        write_ply(model, sparse / "points3D.ply")
        print(f"Added {surfaces} depth points")
    copy_images(names, args.ir, args.out / "images")
    print(f"{model.num_reg_images()} registered images, {model.num_points3D()} points in {sparse}")


if __name__ == "__main__":
    main()
