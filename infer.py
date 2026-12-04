import argparse
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image
import torch

from model import VGGTIR, WEIGHTS


EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def images_in(folder):
    files = [p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS and p.is_file()]
    return sorted(
        files, key=lambda p: [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", p.name.lower())]
    )


def crop_geometry(width, height):
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    scale = 512 / side
    transform = np.array(
        [[scale, 0, (0.5 - left) * scale - 0.5], [0, scale, (0.5 - top) * scale - 0.5], [0, 0, 1]]
    )
    return (left, top, left + side, top + side), transform


def resized(image, box, mode):
    return np.array(image.convert(mode).crop(box).resize((512, 512), Image.Resampling.BILINEAR))


def registered_support(image, box):
    raw = np.asarray(image.convert("L"))
    _, labels = cv2.connectedComponents((raw <= 2).astype(np.uint8), connectivity=8)
    border = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    mask = ~np.isin(labels, border[border != 0])
    return np.array(Image.fromarray(mask).crop(box).resize((512, 512), Image.Resampling.NEAREST))


def read_inputs(files, rgb_dir=None):
    rgb_files = {p.stem: p for p in images_in(rgb_dir)} if rgb_dir else {}
    gray, sizes, transforms = [], [], []
    rgb, present, masks = [], [], []
    for path in files:
        with Image.open(path) as im:
            if im.mode.startswith(("I", "F")):
                raise ValueError(f"{path}: convert sensor values to an 8-bit IR image first")
            box, transform = crop_geometry(*im.size)
            sizes.append(im.size)
            transforms.append(transform)
            gray.append(resized(im, box, "L"))
            if not rgb_files:
                continue
            matched = path.stem in rgb_files
            present.append(matched)
            if matched:
                with Image.open(rgb_files[path.stem]) as visible:
                    if visible.size != im.size:
                        raise ValueError(f"{path.name}: registered RGB must match the native IR dimensions")
                    rgb.append(resized(visible, box, "RGB"))
                masks.append(registered_support(im, box))
            else:
                rgb.append(np.zeros((512, 512, 3), dtype=np.uint8))
                masks.append(np.zeros((512, 512), dtype=bool))
    ir = torch.from_numpy(np.stack(gray)).unsqueeze(1).expand(-1, 3, -1, -1).float().div_(255)
    visible_args = {}
    if any(present):
        visible_args = dict(
            rgb=torch.from_numpy(np.stack(rgb)).permute(0, 3, 1, 2).float().div_(255),
            rgb_mask=torch.tensor(present),
            rgb_support=torch.from_numpy(np.stack(masks)),
        )
    return ir, visible_args, np.array(sizes), np.stack(transforms)


def write_pointmap(path, depth, intrinsics, poses):
    views, height, width = depth.shape
    points = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(views, height, width, 3))
    y, x = np.indices((height, width), dtype=np.float32)
    pixels = np.stack((x, y, np.ones_like(x)), axis=-1)
    for i, (k, pose) in enumerate(zip(intrinsics, poses)):
        camera_points = (pixels @ np.linalg.inv(k).T) * depth[i, ..., None]
        points[i] = (camera_points - pose[:3, 3]) @ pose[:3, :3]
    points.flush()


def main():
    parser = argparse.ArgumentParser(description="Predict IR cameras and optical-axis depths with VGGT-IR.")
    parser.add_argument("--ir", required=True, type=Path, help="Native 8-bit IR image directory")
    parser.add_argument("--rgb", type=Path, help="Registered visible images with matching filename stems")
    parser.add_argument("--frames", type=Path, help="Ordered IR filenames, one per line")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--pointmap", action="store_true", help="Also save a dense [V,512,512,3] world point map"
    )
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    names = args.frames.read_text().splitlines() if args.frames else [p.name for p in images_in(args.ir)]
    if not names:
        parser.error("The input contains no images")
    ir, visible, sizes, transforms = read_inputs([args.ir / n for n in names], args.rgb)
    model = VGGTIR.load(args.weights, args.device)
    pred = model(ir, **visible)
    args.out.mkdir(parents=True, exist_ok=True)
    k = pred["K"].numpy()
    np.savez(
        args.out / "cameras.npz",
        names=np.array(names),
        sizes=sizes,
        K=k,
        K_original=np.linalg.solve(transforms, k),
        w2c=pred["w2c"].numpy(),
        original_to_grid=transforms,
        reference=pred["reference"],
    )
    for key in ("depth", "confidence"):
        np.save(args.out / (key + ".npy"), pred[key].numpy())
    if args.pointmap:
        write_pointmap(args.out / "points.npy", pred["depth"].numpy(), k, pred["w2c"].numpy())
    print(f"{len(names)} cameras, reference {names[pred['reference']]}, predictions in {args.out}")


if __name__ == "__main__":
    main()
