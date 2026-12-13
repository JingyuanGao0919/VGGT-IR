"""Place this file beside PhysIR-Splat's train.py and use it for the first RGBT stage."""

import argparse
from pathlib import Path

import numpy as np
import torch

import train


class RGBTGaussians(train.PhysicalGaussians):
    @torch.no_grad()
    def initialize_thermal(self, source_values, reflectivity=0.05):
        source = torch.as_tensor(np.load(scene / "thermal_source.npy"), device=source_values.device)
        super().initialize_thermal(source.reshape_as(source_values), reflectivity)
        with np.load(scene / "surface_gaussians.npz") as shape:
            self._scaling.copy_(torch.from_numpy(shape["log_scales"]))
            self._rotation.copy_(torch.from_numpy(shape["rotation"]))
            self._opacity.copy_(torch.from_numpy(shape["opacity_logit"]))
        if (scene / "rgb_sh.npy").is_file():
            rgb = torch.from_numpy(np.load(scene / "rgb_sh.npy"))
            self._features_dc.copy_(rgb[:, :1])
            self._features_rest[:, : rgb.shape[1] - 1].copy_(rgb[:, 1:])
        if (scene / "thermal_sh.npy").is_file():
            thermal = torch.from_numpy(np.load(scene / "thermal_sh.npy"))
            self.source_sh[:, : thermal.shape[1]].copy_(thermal)
        if (scene / "reflection.npz").is_file():
            with np.load(scene / "reflection.npz") as reflection:
                rho = torch.as_tensor(reflection["reflectivity"], device=self.reflectivity.device)
                self.reflectivity.copy_(torch.logit(rho.reshape_as(self.reflectivity)))


class RGBTField(train.RadiativeField):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (scene / "thermal_gain.pt").is_file():
            self.source_network.load_state_dict(torch.load(scene / "thermal_gain.pt", map_location="cpu"))
        if (scene / "reflection.npz").is_file():
            with np.load(scene / "reflection.npz") as reflection, torch.no_grad():
                self.environment.copy_(self.environment.new_tensor(reflection["environment"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("-s", "--source", type=Path)
    scene = parser.parse_known_args()[0].source
    train.PhysicalGaussians = RGBTGaussians
    train.RadiativeField = RGBTField
    train.main()
