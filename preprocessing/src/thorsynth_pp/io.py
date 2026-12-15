"""Read and write 3D medical images (NIfTI and DICOM series)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import SimpleITK as sitk

PathLike = Union[str, Path]
LOGGER = logging.getLogger(__name__)

# Tokens that usually mark Dixon water in ImageType / FrameType
_WATER_TOKENS = ("W", "WATER", "Water")


def extract_volume_3d(
    image: sitk.Image,
    volume_index: int = 0,
    log: Optional[logging.Logger] = None,
) -> sitk.Image:
    """Collapse a 4D image to 3D by taking one index on the last axis."""
    logger = log or LOGGER
    dim = image.GetDimension()
    if dim == 3:
        return image
    if dim != 4:
        raise ValueError(f"Cannot extract 3D volume from dimension {dim}")

    size = list(image.GetSize())
    n_vol = size[3]
    if volume_index < 0 or volume_index >= n_vol:
        raise ValueError(
            f"volume_index={volume_index} out of range for size[3]={n_vol}"
        )
    out_size = [size[0], size[1], size[2], 0]
    out_index = [0, 0, 0, int(volume_index)]
    extracted = sitk.Extract(image, out_size, out_index)
    logger.info(
        "Extracted 3D volume index %d / %d (size=%s)",
        volume_index,
        n_vol,
        extracted.GetSize(),
    )
    return extracted


def _frame_type_tokens_pydicom(dicom_dir: Path) -> List[Tuple[int, str]]:
    """Return (frame_index, FrameType/ImageType string) for multi-frame DICOM."""
    try:
        import pydicom
    except ImportError:
        return []

    files = sorted(
        p
        for p in dicom_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".dcm", ".ima", ".img", ""}
    )
    # Prefer real DICOM; skip huge non-dicom by trying a few
    ds = None
    for path in files[:50]:
        try:
            cand = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
            if hasattr(cand, "SOPClassUID") or hasattr(cand, "PixelData"):
                ds = cand
                break
            if getattr(cand, "NumberOfFrames", None):
                ds = cand
                break
        except Exception:
            continue
    if ds is None:
        return []

    out: List[Tuple[int, str]] = []
    n_frames = int(getattr(ds, "NumberOfFrames", 1) or 1)
    shared = getattr(ds, "SharedFunctionalGroupsSequence", None)
    per_frame = getattr(ds, "PerFrameFunctionalGroupsSequence", None)

    def tokens_from(obj) -> str:
        for attr in ("FrameType", "ImageType"):
            val = getattr(obj, attr, None)
            if val is not None:
                if isinstance(val, (list, tuple)):
                    return "\\".join(str(x) for x in val)
                return str(val)
        return ""

    root_type = tokens_from(ds)
    if per_frame is None or n_frames <= 1:
        if root_type:
            out.append((0, root_type))
        return out

    for i, frame in enumerate(per_frame):
        text = tokens_from(frame)
        if not text and shared:
            try:
                text = tokens_from(shared[0])
            except Exception:
                text = root_type
        if not text:
            text = root_type
        out.append((i, text))
    return out


def find_water_volume_index(dicom_dir: Path, log: Optional[logging.Logger] = None) -> Optional[int]:
    """Best-effort: index of Dixon water among multi-frame volumes."""
    logger = log or LOGGER
    frames = _frame_type_tokens_pydicom(dicom_dir)
    if not frames:
        return None
    for idx, text in frames:
        tokens = [t for t in text.replace("\\", " ").replace("/", " ").split() if t]
        if any(tok in tokens for tok in _WATER_TOKENS):
            logger.info("Water frame detected at index %d (type=%r)", idx, text)
            return idx
    logger.info(
        "No water token in FrameType/ImageType; frames=%s",
        frames[:8],
    )
    return None


def read_image(
    image_path: PathLike,
    log: Optional[logging.Logger] = None,
    *,
    image_type_token: Optional[str] = None,
    volume_index: Optional[int] = None,
    prefer_water: bool = False,
) -> sitk.Image:
    """Load a 3D image from a file or a DICOM directory.

    Parameters
    ----------
    image_path:
        Path to a NIfTI/NRRD/MHA file, or to a directory of DICOM slices.
    log:
        Optional logger. Defaults to the module logger.
    image_type_token:
        If reading DICOM, keep only files whose ``ImageType`` (0008,0008)
        contains this token (case-sensitive). Use ``"W"`` for Dixon water
        when contrasts are separate files.
    volume_index:
        If the series loads as 4D (enhanced multi-frame Dixon), extract this
        index on the last axis.
    prefer_water:
        If the series is 4D and ``volume_index`` is None, try to pick the
        water frame via pydicom FrameType/ImageType.
    """
    logger = log or LOGGER
    path = Path(image_path)

    if not path.exists():
        raise FileNotFoundError(f"Image path does not exist: {path}")

    if path.is_dir():
        image = read_dicom_series(
            path, log=logger, image_type_token=image_type_token
        )
    elif path.is_file():
        image = sitk.ReadImage(str(path))
        logger.info("Read image from %s", path)
    else:
        raise ValueError(f"Unsupported image path: {path}")

    if image.GetDimension() == 4:
        idx = volume_index
        if idx is None and prefer_water and path.is_dir():
            idx = find_water_volume_index(path, log=logger)
        if idx is None:
            idx = 0 if prefer_water else None
        if idx is None:
            raise ValueError(
                f"Expected a 3D image, got dimension 4 size={image.GetSize()} "
                f"for {path}. Pass volume_index= or prefer_water=True "
                "(Dixon multi-frame)."
            )
        if idx == 0 and prefer_water and volume_index is None:
            logger.warning(
                "Falling back to volume_index=0 for 4D Dixon (size=%s). "
                "Confirm this is water.",
                image.GetSize(),
            )
        image = extract_volume_3d(image, volume_index=idx, log=logger)

    if image.GetDimension() != 3:
        raise ValueError(
            f"Expected a 3D image, got dimension {image.GetDimension()} for {path}"
        )
    return image


def _dicom_meta(path: str, key: str) -> Optional[str]:
    """Read one DICOM tag via SimpleITK without loading pixels."""
    reader = sitk.ImageFileReader()
    reader.SetFileName(path)
    reader.LoadPrivateTagsOn()
    try:
        reader.ReadImageInformation()
    except Exception:
        return None
    if not reader.HasMetaDataKey(key):
        return None
    return reader.GetMetaData(key)


def _filter_dicom_files(
    file_names: Sequence[str],
    *,
    image_type_token: Optional[str] = None,
    log: Optional[logging.Logger] = None,
) -> list[str]:
    """Deduplicate by SOPInstanceUID and optionally filter by ImageType token."""
    logger = log or LOGGER
    selected: list[str] = []
    seen_sop: set[str] = set()
    skipped_dup = 0
    skipped_type = 0

    for name in file_names:
        sop = _dicom_meta(name, "0008|0018") or name
        if sop in seen_sop:
            skipped_dup += 1
            continue
        if image_type_token is not None:
            image_type = _dicom_meta(name, "0008|0008") or ""
            tokens = [t for t in image_type.replace("\\", " ").split() if t]
            if image_type_token not in tokens:
                skipped_type += 1
                continue
        seen_sop.add(sop)
        selected.append(name)

    if skipped_dup:
        logger.info("Skipped %d duplicate SOPInstanceUID files", skipped_dup)
    if image_type_token is not None:
        logger.info(
            "ImageType filter %r kept %d / skipped %d",
            image_type_token,
            len(selected),
            skipped_type,
        )
    return selected


def read_dicom_series(
    dicom_dir: PathLike,
    log: Optional[logging.Logger] = None,
    *,
    image_type_token: Optional[str] = None,
    series_id: Optional[str] = None,
) -> sitk.Image:
    """Read a DICOM series from a directory.

    Deduplicates by SOPInstanceUID (handles nested+flat copy artifacts).
    Optional ``image_type_token`` selects Dixon contrasts that share one
    SeriesInstanceUID (e.g. water ``W`` vs in-phase ``IP``).
    """
    logger = log or LOGGER
    path = Path(dicom_dir)
    if not path.is_dir():
        raise NotADirectoryError(f"DICOM path is not a directory: {path}")

    reader = sitk.ImageSeriesReader()
    series_ids = list(reader.GetGDCMSeriesIDs(str(path)))
    if not series_ids:
        raise RuntimeError(f"No DICOM series found in {path}")

    if series_id is not None:
        if series_id not in series_ids:
            raise RuntimeError(
                f"Requested series_id not found in {path}: {series_id}"
            )
        chosen = series_id
    else:
        if len(series_ids) > 1:
            logger.warning(
                "Multiple DICOM series found in %s; using the first series ID",
                path,
            )
        chosen = series_ids[0]

    file_names = list(reader.GetGDCMSeriesFileNames(str(path), chosen))
    file_names = _filter_dicom_files(
        file_names, image_type_token=image_type_token, log=logger
    )
    if not file_names:
        raise RuntimeError(
            f"No DICOM files left after filtering in {path}"
            + (
                f" (image_type_token={image_type_token!r})"
                if image_type_token
                else ""
            )
        )

    reader.SetFileNames(file_names)
    image = reader.Execute()
    logger.info("Read DICOM series (%d files) from %s", len(file_names), path)
    return image


def save_image(
    image: sitk.Image,
    image_path: PathLike,
    compression: bool = True,
    dtype: Optional[str] = None,
    log: Optional[logging.Logger] = None,
) -> None:
    """Save an image, optionally casting to float32 or int16.

    Casting rounds floating values before writing int16. Use this carefully
    for CT Hounsfield Units.
    """
    logger = log or LOGGER
    path = Path(image_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    out = image
    if dtype is not None:
        allowed = {"float32", "int16"}
        if dtype not in allowed:
            raise ValueError(f"dtype must be one of {sorted(allowed)}, got {dtype!r}")
        if out.GetPixelID() != sitk.sitkFloat32:
            out = sitk.Cast(out, sitk.sitkFloat32)
        out = sitk.Round(out)
        if dtype == "float32":
            out = sitk.Cast(out, sitk.sitkFloat32)
        else:
            out = sitk.Cast(out, sitk.sitkInt16)

    sitk.WriteImage(out, str(path), useCompression=compression)
    logger.info("Saved image to %s", path)


def ensure_dir(path: PathLike) -> Path:
    """Create a directory if needed and return it as a Path."""
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def path_exists_nonempty(path: PathLike) -> bool:
    """Return True if path exists and is a non-empty file."""
    p = Path(path)
    return p.is_file() and p.stat().st_size > 0
