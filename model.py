from contextlib import nullcontext
from math import pi
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from vggtir.models import GeometryBackbone
from vggtir.models.aggregator import slice_expand_and_flatten
from vggtir.utils.pose_enc import encoding_to_camera


WEIGHTS = Path(__file__).parent / "weights" / "vggtir.pt"


def representative(ir):
    gray = F.interpolate(ir[:, :1], size=(64, 64), mode="area")
    padded = F.pad(gray, (1, 1, 1, 1), mode="replicate")
    dx = padded[..., 1:-1, 2:] - padded[..., 1:-1, :-2]
    dy = padded[..., 2:, 1:-1] - padded[..., :-2, 1:-1]
    direction = torch.atan2(dy, dx).remainder(pi) * (8 / pi)
    distance = (direction - torch.arange(8, device=ir.device).view(1, 8, 1, 1)).abs()
    weights = (1 - torch.minimum(distance, 8 - distance)).clamp_min(0)
    histogram = F.adaptive_avg_pool2d(torch.hypot(dx, dy) * weights, (4, 4))
    features = F.normalize(F.normalize(histogram, dim=1).flatten(1), dim=1)
    return int(torch.argmax(features @ features.mean(0)))


def rigid_inverse(pose):
    rotation = pose[..., :3, :3].transpose(-1, -2)
    translation = -rotation @ pose[..., :3, 3:4]
    return torch.cat((torch.cat((rotation, translation), dim=-1), pose[..., 3:4, :]), dim=-2)


class VGGTIR(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = GeometryBackbone()
        self.ir_dino_lora = nn.Sequential(nn.Linear(4096, 8, bias=False), nn.Linear(8, 1024, bias=False))
        self.rgb_adapter = nn.Sequential(nn.Linear(1024, 32), nn.GELU(), nn.Linear(32, 1024, bias=False))

    @classmethod
    def load(cls, path=WEIGHTS, device="cuda"):
        model = cls()
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        model.load_state_dict(state, assign=True)
        return model.eval().requires_grad_(False).to(device)

    def patch_tokens(self, ir, rgb, mask, support):
        agg = self.backbone.aggregator
        dino = agg.patch_embed
        hidden = []
        hook = dino.blocks[-1].mlp.fc2.register_forward_pre_hook(lambda _, args: hidden.append(args[0]))
        try:
            encoded = dino((ir - agg._resnet_mean.flatten(0, 1)) / agg._resnet_std.flatten(0, 1))
        finally:
            hook.remove()
        start = dino.n_storage_tokens + 1
        delta = self.ir_dino_lora(hidden[0][:, start:])
        patch = dino.norm(encoded["x_prenorm"][:, start:] + dino.blocks[-1].ls2(delta))
        if rgb is not None:
            ids = mask.nonzero().flatten()
            if ids.numel():
                visible = torch.where(support[ids, None], rgb[ids], ir[ids])
                visible = (visible - agg._resnet_mean.flatten(0, 1)) / agg._resnet_std.flatten(0, 1)
                native = dino(visible)["x_norm_patchtokens"]
                residual = self.rgb_adapter(native - encoded["x_norm_patchtokens"][ids])
                coverage = (
                    F.avg_pool2d(support[ids, None].float(), agg.patch_size).flatten(2).transpose(1, 2)
                )
                patch = patch.to(agg.camera_token.dtype).index_add(
                    0, ids, (residual * coverage.to(residual.dtype)).to(agg.camera_token.dtype)
                )
        return patch

    @torch.inference_mode()
    def forward(self, ir, rgb=None, rgb_mask=None, rgb_support=None):
        """Ordered [V,3,512,512] inputs in [0,1]. Outputs use the first input camera as world."""
        views, _, height, width = ir.shape
        ref = representative(ir)
        order = list(range(views))
        order[0], order[ref] = order[ref], order[0]
        inverse = torch.tensor(order).argsort()
        ir = ir[order]
        if rgb is not None:
            rgb = rgb[order]
            rgb_mask = rgb_mask[order] if rgb_mask is not None else ir.new_ones(views, dtype=torch.bool)
            rgb_support = (
                rgb_support[order]
                if rgb_support is not None
                else ir.new_ones((views, height, width), dtype=torch.bool)
            )

        device = self.backbone.aggregator.camera_token.device
        offload = views > 32 and device.type == "cuda"
        agg = self.backbone.aggregator
        amp = nullcontext()
        if device.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            amp = torch.autocast("cuda", dtype=dtype)
        with amp:
            patches = []
            batch = 8 if offload else views
            for first in range(0, views, batch):
                group = slice(first, first + batch)
                visible = (
                    (rgb[group].to(device), rgb_mask[group].to(device), rgb_support[group].to(device))
                    if rgb is not None
                    else (None, None, None)
                )
                patches.append(self.patch_tokens(ir[group].to(device), *visible))
            camera = slice_expand_and_flatten(agg.camera_token, 1, views)
            registers = slice_expand_and_flatten(agg.register_token, 1, views)
            tokens = torch.cat((camera, registers, torch.cat(patches)), dim=1)
            del patches
            _, length, channels = tokens.shape
            rope = tuple(
                t.to(device=device, dtype=torch.float32)
                for t in agg.rope_embed(H=height // agg.patch_size, W=width // agg.patch_size)
            )
            taps = [None] * agg.depth
            for i, kind in enumerate(agg.inter_frame_attention_types):
                tokens, frame = agg._run_frame_block(tokens, 1, views, length, channels, i, rope)
                tokens = agg._run_inter_frame_attention_block(tokens, 1, views, length, channels, i, kind)
                if i in agg.cached_layer_indices:
                    taps[i] = (
                        torch.cat((frame.cpu(), tokens.cpu()), -1)
                        if offload
                        else torch.cat((frame, tokens), -1)
                    )
                del frame
        del tokens
        start = agg.patch_token_start
        camera_tokens = taps[-1][:, :, :start].contiguous().to(device, torch.float32)
        encoded = self.backbone.camera_head([camera_tokens], start)
        extrinsics, intrinsics = encoding_to_camera(encoded, (height, width))
        bottom = extrinsics.new_tensor([0, 0, 0, 1]).expand(1, views, 1, 4)
        poses = torch.cat((extrinsics, bottom), dim=-2)[0]
        poses = poses @ rigid_inverse(poses[:1])
        poses = poses[inverse]
        if ref:
            poses = poses @ rigid_inverse(poses[:1])

        depths, confidences = [], []
        batch = 4 if offload else views
        for first in range(0, views, batch):
            group = slice(first, first + batch)
            layers = [t[:, group].to(device) if t is not None else None for t in taps]
            depth, confidence = self.backbone.dense_head(layers, ir[None, group].to(device), start)
            depths.append(depth[0, ..., 0].cpu())
            confidences.append(confidence[0].cpu())
        return dict(
            w2c=poses.cpu(),
            K=intrinsics[0, inverse].cpu(),
            depth=torch.cat(depths)[inverse],
            confidence=torch.cat(confidences)[inverse],
            reference=ref,
        )
