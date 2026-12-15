from collections.abc import Sequence

import vapoursynth as vs
from vapoursynth import core


def EdgeChromaFix(
    source: vs.VideoNode,
    right: int = 14,
    size: int = 4,
    kernel=core.resize.Spline36,
    *,
    left: int = 0,
    top: int = 0,
    bottom: int = 0,
    planes: Sequence[int] = (2,),
) -> vs.VideoNode:
    """Fix chroma bleeding at the edges of a clip by replacing the bad area
    with a stretched copy of the last clean chroma pixels.

    Commonly needed for Hi8 tapes from some Sony camcorders, which show a
    wrong-colour strip at the right edge. Only the chroma planes listed in
    ``planes`` are fixed; luma is always passed through untouched.

    The input must be YUV — any bit depth (integer or float) and any chroma
    subsampling from 4:4:4 down to 4:1:0 work. All sizes are given in actual
    image (luma) pixels; when the chroma is subsampled they are snapped
    outward to whole chroma samples, so slightly more than requested may be
    fixed.

    This will not work well with coloured objects that appear only at the
    very edge, since their chroma is part of the area being replaced.

    Args:
        source: YUV clip to fix.
        right: Width of the bad chroma area at the right edge, in luma pixels.
        size: Width of the clean chroma strip (in luma pixels) that gets
            stretched over the bad area.
        kernel: Resizer used to stretch the clean strip
            (any ``core.resize.*`` filter).
        left: Width of the bad chroma area at the left edge, in luma pixels.
        top: Height of the bad chroma area at the top edge, in luma pixels.
        bottom: Height of the bad chroma area at the bottom edge, in luma
            pixels.
        planes: Chroma plane index or indices to fix; ``2`` (V) for the typical
            Sony Hi8 defect, ``[1, 2]`` to fix both U and V.
    """
    fmt = source.format
    if fmt is None or fmt.color_family != vs.YUV:
        raise ValueError(
            "EdgeChromaFix: 'source' must be a YUV clip with a set format, "
            f"got {fmt.name if fmt is not None else 'unknown format'}"
        )

    sides = {"left": left, "right": right, "top": top, "bottom": bottom}
    for name, amount in sides.items():
        if not isinstance(amount, int) or amount < 0:
            raise ValueError(
                f"EdgeChromaFix: '{name}' must be a non-negative integer, got {amount!r}"
            )
    if not isinstance(size, int) or size < 1:
        raise ValueError(f"EdgeChromaFix: 'size' must be a positive integer, got {size!r}")
    if isinstance(planes, int):
        planes = [planes]
    try:
        plane_set = {int(p) for p in planes}
    except (TypeError, ValueError):
        raise ValueError(f"EdgeChromaFix: 'planes' must be a plane index or a sequence of plane indices, got {planes!r}")
    if not plane_set or not plane_set <= {1, 2}:
        raise ValueError(
            f"EdgeChromaFix: 'planes' must only contain the chroma plane indices 1 (U) and 2 (V), got {sorted(plane_set)}"
        )

    if not any(sides.values()):
        return source

    def snap(amount: int, luma_dim: int, chroma_dim: int, *, from_start: bool) -> int:
        """Convert an amount of luma pixels to whole chroma samples.

        The affected chroma samples are every sample whose area intersects the
        bad luma range, so the amount snaps outward: ceil for the left/top
        edges (bad range starts at sample 0) and accordingly for the
        right/bottom edges.
        """
        if from_start:
            return (amount * chroma_dim + luma_dim - 1) // luma_dim
        return chroma_dim - (luma_dim - amount) * chroma_dim // luma_dim

    def fix_plane(
        plane: vs.VideoNode,
        amount_left: int,
        amount_right: int,
        amount_top: int,
        amount_bottom: int,
        size_h: int,
        size_v: int,
    ) -> vs.VideoNode:
        """Fix one chroma plane (a GRAY clip at chroma resolution)."""
        w, h = plane.width, plane.height

        for amounts_h, strip_h, names_h, dim in (
            ((amount_left, amount_right), size_h, ("left", "right"), w),
            ((amount_top, amount_bottom), size_v, ("top", "bottom"), h),
        ):
            if amounts_h[0] + amounts_h[1] + strip_h > dim:
                raise ValueError(
                    f"EdgeChromaFix: not enough clean chroma at the {names_h[0]}/"
                    f"{names_h[1]} edges: {amounts_h[0]} + {amounts_h[1]} samples to "
                    f"replace + {strip_h} clean samples exceeds the {dim} chroma "
                    f"samples available"
                )

        for amount, strip, side in (
            (amount_left, size_h, "left"),
            (amount_right, size_h, "right"),
        ):
            if amount == 0:
                continue
            if side == "left":
                kept = plane.std.Crop(left=amount)
                clean = plane.std.Crop(left=amount, right=w - amount - strip)
                plane = core.std.StackHorizontal([kernel(clean, width=amount), kept])
            else:
                kept = plane.std.Crop(right=amount)
                clean = plane.std.Crop(left=w - amount - strip, right=amount)
                plane = core.std.StackHorizontal([kept, kernel(clean, width=amount)])

        for amount, strip, side in (
            (amount_top, size_v, "top"),
            (amount_bottom, size_v, "bottom"),
        ):
            if amount == 0:
                continue
            if side == "top":
                kept = plane.std.Crop(top=amount)
                clean = plane.std.Crop(top=amount, bottom=h - amount - strip)
                plane = core.std.StackVertical([kernel(clean, height=amount), kept])
            else:
                kept = plane.std.Crop(bottom=amount)
                clean = plane.std.Crop(top=h - amount - strip, bottom=amount)
                plane = core.std.StackVertical([kept, kernel(clean, height=amount)])

        return plane

    luma_w, luma_h = source.width, source.height
    u_plane = core.std.ShufflePlanes(source, 1, vs.GRAY)
    v_plane = core.std.ShufflePlanes(source, 2, vs.GRAY)
    chroma_w, chroma_h = u_plane.width, u_plane.height

    size_h = (size * chroma_w + luma_w - 1) // luma_w
    size_v = (size * chroma_h + luma_h - 1) // luma_h
    amounts = (
        snap(left, luma_w, chroma_w, from_start=True),
        snap(right, luma_w, chroma_w, from_start=False),
        snap(top, luma_h, chroma_h, from_start=True),
        snap(bottom, luma_h, chroma_h, from_start=False),
    )

    sources = {1: u_plane, 2: v_plane}
    fixed = {
        p: fix_plane(sources[p], *amounts, size_h, size_v) for p in plane_set
    }

    if fmt.num_planes == 4:
        alpha = core.std.ShufflePlanes(source, 3, vs.GRAY)
        return core.std.ShufflePlanes(
            [source, fixed.get(1, u_plane), fixed.get(2, v_plane), alpha], [0, 0, 0, 0], fmt.id
        )
    return core.std.ShufflePlanes(
        [source, fixed.get(1, u_plane), fixed.get(2, v_plane)], [0, 0, 0], vs.YUV
    )
