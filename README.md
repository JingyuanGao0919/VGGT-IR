# VGGT-IR

VGGT-IR 是面向热红外（TIR）场景的多视角前馈初始化器。它以 TIR 图像为主输入，使用 DINOv3 提取图像特征，通过交替注意力聚合跨视角信息，估计相机内外参、深度和初始场景几何。配准到 TIR 坐标系的 RGB 图像可提供辅助特征。预测的相机与三维点经光束法平差（BA）精化后可用于高斯泼溅初始化。

## 下载

- **VGGT-IR 模型权重**用于新场景推理。下载后放入 `weights/vggtir.pt`。[下载权重](https://huggingface.co/jyGao0919/VGGT-IR/resolve/main/weights/vggtir.pt?download=true)
- **TI-NSD 预置初始化**可按需下载。在项目根目录执行 `tar -xzf tinsd-initializations.tar.gz`，即可在 `tinsd/<场景>/sparse/0/` 下读取相机和点云。原始图像由数据集作者提供。[TI-NSD 官方项目](https://github.com/mzzcdf/Thermal3DGS)

## 推理

使用 Python 3.10 或更新版本，在本目录下运行。将同一台 TIR 相机拍摄的同尺寸、去畸变 8 位图像放入 `data/ir/`，图像按文件名中的数字排序。脚本默认加载 `weights/vggtir.pt`。

```bash
python -m pip install -r requirements.txt
python infer.py --ir data/ir --out runs/pred
```

使用 RGB 辅助时，将配准后的 RGB 图像放入 `data/rgb/`。对应的 RGB 与 TIR 图像须尺寸一致、文件主名相同。RGB 可以只覆盖部分图像。

```bash
python infer.py --ir data/ir --rgb data/rgb --out runs/pred_rgb
```

`cameras.npz` 中的 `w2c` 为世界到相机的变换，`K_original` 为 TIR 原图内参。`depth.npy` 和 `confidence.npy` 分别保存相对尺度的光轴深度与逐像素置信度。`--pointmap` 另存 `points.npy`，其坐标系以首幅 TIR 图像的相机为原点。可用 `--device cuda:1` 或 `--device cpu` 指定推理设备。

## BA、COLMAP 与 3DGS 初始化

BA 从预测的相机和深度反投影点出发，利用原图上的跨视角观测精化位姿、共享内参和三维点。导出时保留 BA 轨迹点，以这些点校准局部预测深度，再融合通过多视图光度一致性与往返投影检验的表面点。

```bash
python export.py build --ir data/ir --pred runs/pred --out runs/scene
```

使用 RGB 辅助预测时，将 `--pred` 改为 `runs/pred_rgb`。COLMAP 可直接打开 `runs/scene/sparse/0/` 读取相机内参、位姿和点云。为 3DGS 类方法初始化时，从该稀疏模型读取相机，用 `points3D.ply` 中的坐标和灰度初始化高斯中心与颜色，图像使用 `runs/scene/images/` 中的 TIR 原图。

## 致谢与引用

感谢 VGGT、MapAnything 和 DINOv3 的作者公开论文与实现。[VGGT](https://openaccess.thecvf.com/content/CVPR2025/html/Wang_VGGT_Visual_Geometry_Grounded_Transformer_CVPR_2025_paper.html) · [MapAnything](https://map-anything.github.io/) · [DINOv3](https://arxiv.org/abs/2508.10104)

TI-NSD 引用首次发布该数据集的 ECCV 2024 论文，PhysIR-Splat 引用 CVPR 2026 论文。[TI-NSD 原始论文](https://arxiv.org/abs/2409.08042) · [PhysIR-Splat](https://openaccess.thecvf.com/content/CVPR2026/html/Gao_PhysIR-Splat_Physically_Consistent_Thermal_Infrared_Radiative_Transfer_in_3D_Gaussian_CVPR_2026_paper.html)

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
