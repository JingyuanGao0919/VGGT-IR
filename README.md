# VGGT-IR

VGGT-IR estimates camera poses, intrinsics, and scene geometry from multi-view thermal infrared (TIR) images. It extracts image features with DINOv3 and combines information across views through alternating attention. Registered RGB images can provide additional features. Bundle adjustment (BA) refines the predicted cameras and 3D points for Gaussian splatting.

## Downloads

- **Model weights.** Save the checkpoint as `weights/vggtir.pt` to run inference on your own images. [Download weights](https://huggingface.co/jyGao0919/VGGT-IR/resolve/main/weights/vggtir.pt?download=true)
- **TI-NSD initializations (optional).** Extract `tinsd-initializations.tar.gz` from the repository root with `tar -xzf tinsd-initializations.tar.gz`. Each scene's cameras and point cloud are in `tinsd/<scene>/sparse/0/`. The original images are available from the dataset authors. [Download initializations](https://github.com/JingyuanGao0919/VGGT-IR/releases/download/v1.0/tinsd-initializations.tar.gz) · [TI-NSD project](https://github.com/mzzcdf/Thermal3DGS)

## Inference

Use Python 3.10 or later and run the commands below from the repository root. Place undistorted 8-bit TIR images from the same camera in `data/ir/`. Use images of the same resolution. The script sorts filenames in natural numeric order.

```bash
python -m pip install -r requirements.txt
python infer.py --ir data/ir --out runs/pred
```

To use RGB assistance, place the registered RGB images in `data/rgb/`. Match the filename stem and resolution of each corresponding TIR image. RGB images may be supplied for a subset of views.

```bash
python infer.py --ir data/ir --rgb data/rgb --out runs/pred_rgb
```

In `cameras.npz`, `w2c` contains the world-to-camera transforms and `K_original` contains intrinsics at the original TIR resolution. `depth.npy` stores relative-scale optical-axis depth and `confidence.npy` stores per-pixel confidence. Add `--pointmap` to save dense 3D coordinates in `points.npy`, expressed in the first TIR camera's coordinate system. Use `--device` to select a device such as `cuda:1` or `cpu`.

## Bundle adjustment and export for Gaussian splatting

BA starts from the predicted cameras and points back-projected from depth. It refines camera poses, shared intrinsics, and 3D points using observations across the original images. The exporter keeps the refined track points, uses them to calibrate local depth, and fuses surface samples supported by photometric and round-trip projection checks.

```bash
python export.py build --ir data/ir --pred runs/pred --out runs/scene
```

For RGB-assisted predictions, use `--pred runs/pred_rgb`. Open `runs/scene/sparse/0/` in COLMAP to inspect the reconstruction. For Gaussian splatting, load the cameras from this sparse model, use `points3D.ply` for the initial Gaussian centers and grayscale colors, and read the original TIR images from `runs/scene/images/`.

## Acknowledgments and citations

We thank the authors of VGGT, MapAnything, and DINOv3 for sharing their work. [VGGT](https://openaccess.thecvf.com/content/CVPR2025/html/Wang_VGGT_Visual_Geometry_Grounded_Transformer_CVPR_2025_paper.html) · [MapAnything](https://map-anything.github.io/) · [DINOv3](https://arxiv.org/abs/2508.10104)

For TI-NSD, cite the ECCV 2024 paper that introduced the dataset. For PhysIR-Splat, cite the CVPR 2026 paper. [TI-NSD paper](https://arxiv.org/abs/2409.08042) · [PhysIR-Splat paper](https://openaccess.thecvf.com/content/CVPR2026/html/Gao_PhysIR-Splat_Physically_Consistent_Thermal_Infrared_Radiative_Transfer_in_3D_Gaussian_CVPR_2026_paper.html)

<details>
<summary>BibTeX</summary>

```bibtex
@inproceedings{wang2025vggt,
  author    = {Jianyuan Wang and Minghao Chen and Nikita Karaev and Andrea Vedaldi
               and Christian Rupprecht and David Novotny},
  title     = {{VGGT}: Visual Geometry Grounded Transformer},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages     = {5294--5306},
  year      = {2025}
}

@inproceedings{keetha2026mapanything,
  author    = {Nikhil Keetha and Norman Müller and Johannes Schönberger and Lorenzo Porzi
               and Yuchen Zhang and Tobias Fischer and Arno Knapitsch and Duncan Zauss
               and Ethan Weber and Nelson Antunes and Jonathon Luiten and Manuel Lopez-Antequera
               and Samuel {Rota Bulò} and Christian Richardt and Deva Ramanan
               and Sebastian Scherer and Peter Kontschieder},
  title     = {{MapAnything}: Universal Feed-Forward Metric {3D} Reconstruction},
  booktitle = {International Conference on 3D Vision (3DV)},
  year      = {2026}
}

@misc{simeoni2025dinov3,
  author        = {Oriane Siméoni and Huy V. Vo and Maximilian Seitzer and Federico Baldassarre
                   and Maxime Oquab and Cijo Jose and Vasil Khalidov and Marc Szafraniec
                   and Seungeun Yi and Michaël Ramamonjisoa and Francisco Massa and Daniel Haziza
                   and Luca Wehrstedt and Jianyuan Wang and Timothée Darcet and Théo Moutakanni
                   and Leonel Sentana and Claire Roberts and Andrea Vedaldi and Jamie Tolan
                   and John Brandt and Camille Couprie and Julien Mairal and Hervé Jégou
                   and Patrick Labatut and Piotr Bojanowski},
  title         = {{DINOv3}},
  archivePrefix = {arXiv},
  eprint        = {2508.10104},
  year          = {2025}
}

@inproceedings{chen2024thermal3dgs,
  author    = {Qian Chen and Shihao Shu and Xiangzhi Bai},
  title     = {{Thermal3D-GS}: Physics-Induced {3D} Gaussians for Thermal Infrared Novel-View Synthesis},
  booktitle = {European Conference on Computer Vision (ECCV)},
  pages     = {253--269},
  year      = {2024}
}

@inproceedings{gao2026physirsplat,
  author    = {Jingyuan Gao and Yumeng Hu and Fei Gao and Mingjin Zhang},
  title     = {{PhysIR-Splat}: Physically Consistent Thermal Infrared Radiative Transfer in {3D} Gaussian Splatting},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages     = {11818--11828},
  year      = {2026}
}
```

</details>
