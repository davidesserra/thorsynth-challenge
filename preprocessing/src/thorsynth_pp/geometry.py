"""Geometry helpers: spacing, origin, direction, and grid comparisons."""

from __future__ import annotations

import logging
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
import SimpleITK as sitk

LOGGER = logging.getLogger(__name__)

GeometryTuple = Tuple[Tuple[int, ...], Tuple[float, ...], Tuple[float, ...], Tuple[float, ...]]


def get_geometry(image: sitk.Image) -> dict:
    """Return size, spacing, origin and direction as plain Python types."""
    return {
        "size": tuple(int(v) for v in image.GetSize()),
        "spacing": tuple(float(v) for v in image.GetSpacing()),
        "origin": tuple(float(v) for v in image.GetOrigin()),
        "direction": tuple(float(v) for v in image.GetDirection()),
        "dimension": int(image.GetDimension()),
    }


def copy_geometry(source: sitk.Image, target: sitk.Image) -> sitk.Image:
    """Copy spacing, origin and direction from source onto target (same size required)."""
    if source.GetSize() != target.GetSize():
        raise ValueError(
            "Cannot copy geometry: size mismatch "
            f"{source.GetSize()} vs {target.GetSize()}"
        )
    out = sitk.Image(target)
    out.SetSpacing(source.GetSpacing())
    out.SetOrigin(source.GetOrigin())
    out.SetDirection(source.GetDirection())
    return out


def geometries_match(
    image_a: sitk.Image,
    image_b: sitk.Image,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-5,
    check_size: bool = True,
) -> bool:
    """Return True if size/spacing/origin/direction match within tolerance."""
    if check_size and tuple(image_a.GetSize()) != tuple(image_b.GetSize()):
        return False
    if not np.allclose(image_a.GetSpacing(), image_b.GetSpacing(), rtol=rtol, atol=atol):
        return False
    if not np.allclose(image_a.GetOrigin(), image_b.GetOrigin(), rtol=rtol, atol=atol):
        return False
    if not np.allclose(
        image_a.GetDirection(), image_b.GetDirection(), rtol=rtol, atol=atol
    ):
        return False
    return True


def assert_geometries_match(
    image_a: sitk.Image,
    image_b: sitk.Image,
    *,
    name_a: str = "image_a",
    name_b: str = "image_b",
    rtol: float = 1e-5,
    atol: float = 1e-5,
) -> None:
    """Raise ValueError with a clear message if geometries differ."""
    ga = get_geometry(image_a)
    gb = get_geometry(image_b)
    mismatches = []
    if ga["size"] != gb["size"]:
        mismatches.append(f"size: {ga['size']} vs {gb['size']}")
    if not np.allclose(ga["spacing"], gb["spacing"], rtol=rtol, atol=atol):
        mismatches.append(f"spacing: {ga['spacing']} vs {gb['spacing']}")
    if not np.allclose(ga["origin"], gb["origin"], rtol=rtol, atol=atol):
        mismatches.append(f"origin: {ga['origin']} vs {gb['origin']}")
    if not np.allclose(ga["direction"], gb["direction"], rtol=rtol, atol=atol):
        mismatches.append(f"direction: {ga['direction']} vs {gb['direction']}")
    if mismatches:
        detail = "; ".join(mismatches)
        raise ValueError(f"Geometry mismatch between {name_a} and {name_b}: {detail}")


def nearly_isotropic(
    image: sitk.Image, target_spacing: float = 1.0, tol: float = 1e-3
) -> bool:
    """Return True if all voxel spacings are close to target_spacing."""
    spacing = np.asarray(image.GetSpacing(), dtype=float)
    return bool(np.allclose(spacing, target_spacing, atol=tol, rtol=0.0))


def describe_geometry(image: sitk.Image) -> str:
    """Human-readable one-line geometry summary."""
    g = get_geometry(image)
    return (
        f"size={g['size']} spacing={tuple(round(s, 4) for s in g['spacing'])} "
        f"origin={tuple(round(o, 3) for o in g['origin'])}"
    )


def same_native_grid(
    image_a: sitk.Image,
    image_b: sitk.Image,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-5,
    log: Optional[logging.Logger] = None,
) -> bool:
    """Check whether two images share the same native voxel grid.

    Useful to decide whether Br40 and Bl60 can share one registration transform.
    """
    logger = log or LOGGER
    match = geometries_match(image_a, image_b, rtol=rtol, atol=atol)
    if match:
        logger.info("Images share the same native geometry")
    else:
        logger.warning(
            "Images do not share the same native geometry (%s vs %s)",
            describe_geometry(image_a),
            describe_geometry(image_b),
        )
    return match


def permute_and_flip(
    image: sitk.Image,
    order: Sequence[int] = (0, 1, 2),
    flip: Sequence[bool] = (False, False, False),
    reset_direction: bool = False,
    log: Optional[logging.Logger] = None,
) -> sitk.Image:
    """Optionally permute and/or flip image axes.

    By default the direction matrix is preserved via SimpleITK filters.
    Set reset_direction=True only when you intentionally want an identity
    direction after manual axis correction (use with care).
    """
    logger = log or LOGGER
    if len(order) != 3 or sorted(order) != [0, 1, 2]:
        raise ValueError(f"order must be a permutation of 0,1,2; got {order}")
    if len(flip) != 3:
        raise ValueError(f"flip must have length 3; got {flip}")

    out = sitk.PermuteAxes(image, list(order))
    out = sitk.Flip(out, list(flip))
    if reset_direction:
        out.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
        logger.warning("Direction matrix reset to identity after permute/flip")
    logger.info("Applied axis order=%s flip=%s", list(order), list(flip))
    return out
