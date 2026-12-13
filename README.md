# VGGT-IR

VGGT-IR estimates camera poses, intrinsics, and scene geometry from multi-view thermal infrared (TIR) images. It extracts image features with DINOv3 and combines information across views through alternating attention. Registered RGB images can provide additional features. Bundle adjustment (BA) refines the predicted cameras and 3D points for Gaussian splatting.

## Downloads

- **Model weights.** Save the checkpoint as `weights/vggtir.pt` to run inference on your own images. [Download weights](https://huggingface.co/jyGao0919/VGGT-IR/resolve/main/weights/vggtir.pt?download=true)
- **TI-NSD initializations (optional).** Extract `tinsd-initializations.tar.gz` from the repository root with `tar -xzf tinsd-initializations.tar.gz`. Each scene's cameras and point cloud are in `tinsd/<scene>/sparse/0/`. The original images are available from the dataset authors [4]. [Download initializations](https://github.com/JingyuanGao0919/VGGT-IR/releases/download/v1.0/tinsd-initializations.tar.gz) · [TI-NSD project](https://github.com/mzzcdf/Thermal3DGS)
- **RGBT-Scenes initializations (optional).** Extract `rgbt-initializations.tar.gz` from the repository root with `tar -xzf rgbt-initializations.tar.gz`. Each scene's cameras and point cloud are in `rgbt/<scene>/sparse/0/`, with Gaussian attributes in `rgbt/<scene>/`. The original images are available from the dataset authors [5]. [Download initializations](https://github.com/JingyuanGao0919/VGGT-IR/releases/download/v1.1/rgbt-initializations.tar.gz) · [RGBT-Scenes project](https://github.com/chen-hangyu/Thermal-Gaussian-main)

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

### Paired RGB and thermal initialization for 3DGS

Use the RGB-assisted prediction above with a registered RGB image for each TIR view. VGGT-IR refines the cameras with RGB feature tracks, aligns depth to sparse landmarks, and fuses local surface patches into oriented Gaussians with separate RGB and thermal appearance.

```bash
python export_rgbt.py --ir data/ir --rgb data/rgb --pred runs/pred_rgb --out runs/rgbt
```

Add `--sparse path/to/sparse/0` to retain matching COLMAP cameras and tracks. Use `images/` and `sparse/0/` for RGB 3DGS. [load_rgbt.py](load_rgbt.py) loads the paired Gaussian attributes.

## Acknowledgements

We thank the authors of VGGT, MapAnything, and DINOv3 for sharing their work.

## References

[1] J. Wang, M. Chen, N. Karaev, A. Vedaldi, C. Rupprecht, and D. Novotny, “VGGT: Visual Geometry Grounded Transformer,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2025, pp. 5294–5306. [Paper](https://openaccess.thecvf.com/content/CVPR2025/html/Wang_VGGT_Visual_Geometry_Grounded_Transformer_CVPR_2025_paper.html)

[2] N. Keetha et al., “MapAnything: Universal Feed-Forward Metric 3D Reconstruction,” in *Proc. Int. Conf. 3D Vision (3DV)*, 2026, pp. 499–509. [Paper](https://doi.org/10.1109/3DV69130.2026.00054)

[3] O. Siméoni et al., “DINOv3,” *Transactions on Machine Learning Research*, 2026. [Paper](https://openreview.net/forum?id=2NlGyqNjns)

[4] Q. Chen, S. Shu, and X. Bai, “Thermal3D-GS: Physics-Induced 3D Gaussians for Thermal Infrared Novel-View Synthesis,” in *Proc. European Conf. Computer Vision (ECCV)*, 2024, pp. 253–269. [TI-NSD paper](https://doi.org/10.1007/978-3-031-73383-3_15)

[5] R. Lu et al., “ThermalGaussian: Thermal 3D Gaussian Splatting,” in *Proc. Int. Conf. Learning Representations (ICLR)*, 2025. [RGBT-Scenes paper](https://openreview.net/forum?id=ybFRoGxZjs)

<details>
<summary>BibTeX for references [1]–[5]</summary>

```bibtex
@inproceedings{wang2025vggt,
  author    = {Wang, Jianyuan and Chen, Minghao and Karaev, Nikita and Vedaldi, Andrea
               and Rupprecht, Christian and Novotny, David},
  title     = {{VGGT}: Visual Geometry Grounded Transformer},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages     = {5294--5306},
  year      = {2025}
}

@inproceedings{keetha2026mapanything,
  author    = {Keetha, Nikhil and Müller, Norman and Schönberger, Johannes and Porzi, Lorenzo
               and Zhang, Yuchen and Fischer, Tobias and Knapitsch, Arno and Zauss, Duncan
               and Weber, Ethan and Antunes, Nelson and Luiten, Jonathon
               and Lopez-Antequera, Manuel and Rota Bulò, Samuel and Richardt, Christian
               and Ramanan, Deva and Scherer, Sebastian and Kontschieder, Peter},
  title     = {{MapAnything}: Universal Feed-Forward Metric {3D} Reconstruction},
  booktitle = {2026 International Conference on 3D Vision (3DV)},
  pages     = {499--509},
  publisher = {IEEE},
  year      = {2026}
}

@article{simeoni2026dinov3,
  author    = {Siméoni, Oriane and Vo, Huy V. and Seitzer, Maximilian and Baldassarre, Federico
               and Oquab, Maxime and Jose, Cijo and Khalidov, Vasil and Szafraniec, Marc
               and Yi, Seung Eun and Ramamonjisoa, Michael and Massa, Francisco and Haziza, Daniel
               and Wehrstedt, Luca and Wang, Jianyuan and Darcet, Timothée and Moutakanni, Théo
               and Sentana, Leonel and Roberts, Claire and Vedaldi, Andrea and Tolan, Jamie
               and Brandt, John and Couprie, Camille and Mairal, Julien and Jegou, Herve
               and Labatut, Patrick and Bojanowski, Piotr},
  title     = {{DINOv3}},
  journal   = {Transactions on Machine Learning Research},
  year      = {2026}
}

@inproceedings{chen2024thermal3dgs,
  author    = {Chen, Qian and Shu, Shihao and Bai, Xiangzhi},
  title     = {{Thermal3D-GS}: Physics-Induced {3D} Gaussians for Thermal Infrared Novel-View Synthesis},
  booktitle = {Computer Vision – ECCV 2024},
  pages     = {253--269},
  publisher = {Springer Nature Switzerland},
  year      = {2024}
}

@inproceedings{lu2025thermalgaussian,
  author    = {Lu, Rongfeng and Chen, Hangyu and Zhu, Zunjie and Qin, Yuhang and Lu, Ming
               and Zhang, Le and Yan, Chenggang and Xue, Anke},
  title     = {{ThermalGaussian}: Thermal {3D} Gaussian Splatting},
  booktitle = {The Thirteenth International Conference on Learning Representations},
  year      = {2025}
}
```

</details>

## Paper Reference

If you use VGGT-IR, please cite the PhysIR-Splat paper.

[6] J. Gao, Y. Hu, F. Gao, and M. Zhang, “PhysIR-Splat: Physically Consistent Thermal Infrared Radiative Transfer in 3D Gaussian Splatting,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2026, pp. 11818–11828. [Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Gao_PhysIR-Splat_Physically_Consistent_Thermal_Infrared_Radiative_Transfer_in_3D_Gaussian_CVPR_2026_paper.html)

```bibtex
@inproceedings{gao2026physir,
  author    = {Gao, Jingyuan and Hu, Yumeng and Gao, Fei and Zhang, Mingjin},
  title     = {{PhysIR-Splat}: Physically Consistent Thermal Infrared Radiative Transfer in {3D} Gaussian Splatting},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages     = {11818--11828},
  year      = {2026}
}
```
