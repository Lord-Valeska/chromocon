"""In-process F2 replacement for engine.pointwise_dapi. The file engine.py is not edited."""

from __future__ import annotations

import torch

from model.coordinate_contract import XY_UM
from model.round3.r3r1_2_joint import centers_from
from v13_dapi_geometry.operators import (
    L_CAM,
    gaussian_nll,
    nodes_from_segments,
    point_density,
    render_emitters,
    speed_panel_segments,
)


def place(local, rotation, translation, delta):
    moved = local @ rotation.transpose(0, 1) + translation.reshape(1, 3)
    return torch.cat([moved[:, :2], moved[:, 2:] + delta], dim=1)


def _emit(layout, theta, rotation, translation, delta, sigma_value):
    positions = []
    weights = []
    step = float(sigma_value) * 0.125
    for item in layout:
        controls = theta[item["offset"]:item["offset"] + item["n_coeff"] * 3].reshape(item["n_coeff"], 3)
        knots = item["knots"].to(device=theta.device, dtype=theta.dtype)
        segments = speed_panel_segments(knots, controls.detach(), step, 250.0)
        local, weight = nodes_from_segments(knots, controls, segments, 4)
        positions.append(place(local, rotation, translation, delta))
        weights.append(weight)
    return torch.cat(positions, dim=0), torch.cat(weights, dim=0)


class F2NLL(torch.autograd.Function):
    layout = None

    @staticmethod
    def forward(ctx, theta, gain, background, tau, delta, z_plane, sigma, rotation, translation, xy, mask_z, adu):
        rotation_c = rotation.detach()
        translation_c = translation.detach()
        with torch.no_grad():
            origins, weights = _emit(F2NLL.layout, theta, rotation_c, translation_c, delta, sigma)
            centers = torch.stack([xy[:, 0], xy[:, 1], mask_z * z_plane], dim=1)
            spacing = (XY_UM, XY_UM, float(z_plane.detach()))
            density = render_emitters(centers, origins, weights, sigma, spacing, "point")
            loss = gaussian_nll(adu, density, gain, background, tau)
        residual = adu - gain * (density / L_CAM) - background
        ctx.save_for_backward(theta, gain, background, tau, delta, z_plane, sigma, rotation_c, translation_c, xy, mask_z)
        ctx.residual = residual.detach()
        ctx.mean_f = (density / L_CAM).detach()
        return loss

    @staticmethod
    def backward(ctx, grad_out):
        theta, gain, background, tau, delta, z_plane, sigma, rotation, translation, xy, mask_z = ctx.saved_tensors
        scale = grad_out.detach()
        residual = ctx.residual
        mean_f = ctx.mean_f
        inv = residual / (tau * tau)
        grad_gain = scale * torch.sum(inv * (-mean_f))
        grad_background = scale * torch.sum(-inv)
        grad_tau = scale * (torch.sum(-(residual ** 2) / (tau ** 3)) + residual.numel() / tau)
        cot = scale * (-inv) * (gain / L_CAM)
        with torch.enable_grad():
            theta_l = theta.detach().requires_grad_(True)
            delta_l = delta.detach().requires_grad_(True)
            z_l = z_plane.detach().requires_grad_(True)
            sigma_l = sigma.detach().requires_grad_(True)
            spacing = (XY_UM, XY_UM, float(z_plane.detach()))
            step = float(sigma.detach()) * 0.125
            for item in F2NLL.layout:
                controls = theta_l[item["offset"]:item["offset"] + item["n_coeff"] * 3].reshape(item["n_coeff"], 3)
                knots = item["knots"].to(device=theta_l.device, dtype=theta_l.dtype)
                with torch.no_grad():
                    segments = speed_panel_segments(knots, controls.detach(), step, 250.0)
                for start in range(0, len(segments), 40):
                    local, weight = nodes_from_segments(knots, controls, segments[start:start + 40], 4)
                    placed = place(local, rotation, translation, delta_l)
                    centers = torch.stack([xy[:, 0], xy[:, 1], mask_z * z_l], dim=1)
                    piece = point_density(centers, placed, sigma_l) @ weight
                    torch.autograd.backward(piece, cot)
                    del local, weight, placed, piece, centers
        return (
            theta_l.grad, grad_gain, grad_background, grad_tau, delta_l.grad, z_l.grad, sigma_l.grad,
            None, None, None, None, None,
        )


def install(state):
    import engine

    layout = []
    knots_of = {row["chromosome"]: row["knots"] for row in state["curves"]}
    for curve in state["gpu_curves"]:
        layout.append({
            "chromosome": curve["chromosome"],
            "offset": int(curve["offset"]),
            "n_coeff": int(curve["n_coeff"]),
            "knots": knots_of[curve["chromosome"]],
        })
    F2NLL.layout = layout

    def pointwise(curves, theta, voxels, gain, background, camera_tau, delta, z_plane, psf, rotation, translation):
        del curves
        sigma = psf if torch.is_tensor(psf) else torch.as_tensor(psf, dtype=theta.dtype, device=theta.device)
        return F2NLL.apply(
            theta, gain, background, camera_tau, delta, z_plane, sigma, rotation, translation,
            voxels["xy"], voxels["mask_z"], voxels["adu"],
        )

    engine.pointwise_dapi = pointwise
    state["dapi_chunk"] = 10 ** 9
    state["v13_forward"] = "F2_speed_panels_0.125_sigma_point"
    return pointwise
