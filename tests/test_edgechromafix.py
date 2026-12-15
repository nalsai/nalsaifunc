import sys
import numpy as np
import vapoursynth as vs

"""Pixel-exact tests for EdgeChromaFix. Run: python tests/test_edgechromafix.py

Needs only: pip install vapoursynth numpy
"""
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nalsaifunc import EdgeChromaFix

core = vs.core
failures = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f"  {detail}" if detail and not cond else ""))
    if not cond:
        failures.append(name)


def make_clip(fmt, w, h, frames):
    """Build a clip from explicit numpy planes: frames = [ [Y, U, V(, A)], ... ]."""
    template = core.std.BlankClip(width=w, height=h, format=fmt, length=len(frames), fpsnum=24, fpsden=1)
    held = []
    for arrs in frames:
        f = template.get_frame(0).copy()
        for p, data in enumerate(arrs):
            np.asarray(f[p])[:] = data
        held.append(f)
    return template.std.ModifyFrame(clips=[template], selector=lambda n, f: held[n])


def get_planes(clip, frame_idx=0):
    f = clip.get_frame(frame_idx)
    return [np.asarray(f[p]) for p in range(f.format.num_planes)]


def expect_error(name, fn, needle):
    try:
        fn()
    except ValueError as e:
        check(name, needle in str(e), f"got: {e}")
        return
    except Exception as e:  # noqa: BLE001
        check(name, False, f"wrong exception type {type(e).__name__}: {e}")
        return
    check(name, False, "no exception raised")


W, H = 32, 16
y1 = np.full((H, W), 235, np.uint8)
u_flat = np.full((H, W), 144, np.uint8)
u_ramp = np.tile(100 + np.arange(W, dtype=np.uint8), (H, 1))
v_ramp = np.tile(160 + np.arange(W, dtype=np.uint8) * 2, (H, 1))  # 160..240 over width
u420 = np.full((8, 16), 100, np.uint8)
u410 = np.full((4, 8), 100, np.uint8)
u422 = np.full((16, 16), 100, np.uint8)

# ================================================================ 444P8 exact
src = make_clip(vs.YUV444P8, W, H, [[y1, u_ramp, v_ramp], [y1, u_ramp, v_ramp[::-1]]])
res = EdgeChromaFix(src, right=14, size=4)
Y0, U0, V0 = get_planes(res, 0)
Y1, U1, V0b = get_planes(res, 1)
check("444: output format preserved", res.format.name == "YUV444P8" and res.width == W and res.height == H)
check("444: Y untouched", np.array_equal(Y0, y1) and np.array_equal(Y1, y1))
check("444: U untouched by default (V-only)", np.array_equal(U0, u_ramp) and np.array_equal(U1, u_ramp))
check("444: V kept region exact", np.array_equal(V0[:, :18], v_ramp[:, :18]))
check("444: V strip monotone", bool(np.all(np.diff(V0[8, 17:]) >= 0)))
check("444: V strip >= last clean col", np.all(V0[:, 18:] >= v_ramp[8, 13]))
check("444: V strip within range", np.all(V0 <= 240))
check("444: frames processed independently", np.array_equal(V0b[:, :18], v_ramp[::-1][:, :18]))
res_pos = EdgeChromaFix(src, 14, 4)
check("444: positional args identical", np.array_equal(get_planes(res_pos, 0)[2], V0))
res_b = EdgeChromaFix(src, right=14, size=4, kernel=core.resize.Bilinear)
check("444: custom kernel works", get_planes(res_b, 0)[2][8, 31] >= v_ramp[8, 13])

# planes selection
res_both = EdgeChromaFix(src, right=14, size=4, planes=[1, 2])
Yb, Ub, Vb = get_planes(res_both, 0)
check("444: planes=[1,2] fixes U (kept exact)", np.array_equal(Ub[:, :18], u_ramp[:, :18]))
check("444: planes=[1,2] fixes U strip", np.all(Ub[:, 18:] >= u_ramp[8, 13]))
check("444: planes=[1,2] fixes V", np.array_equal(Vb[:, :18], v_ramp[:, :18]))
res_u = EdgeChromaFix(src, right=14, size=4, planes=[1])
Yu, Uu, Vu = get_planes(res_u, 0)
check("444: planes=[1] fixes U, V untouched", np.all(Uu[:, 18:] >= u_ramp[8, 13]) and np.array_equal(Vu, v_ramp))

# ================================================================ 420P8
# chroma 16x8: V=160 everywhere except col15=240; right=14 luma -> replace cols 9..15,
# scale cols 7..8 (160,160) -> whole replaced region becomes 160
v_step = np.full((8, 16), 160, np.uint8)
v_step[:, 15] = 240
res = EdgeChromaFix(make_clip(vs.YUV420P8, W, H, [[y1, u420, v_step]]), right=14, size=4)
Y0, U0, V0 = get_planes(res)
check("420: format preserved", res.format.name == "YUV420P8")
check("420: V kept exact", np.array_equal(V0[:, :9], v_step[:, :9]))
check("420: V replaced region = 160 (step inside replaced area is stretched over)", np.all(V0[:, 9:] == 160), f"row: {V0[4]}")
check("420: U untouched (V-only default)", np.all(U0 == 100))
check("420: Y bit-exact", np.array_equal(Y0, y1))

# boundary case: step on the last kept column, stretched with Bilinear (no ringing):
# the step must spread as a bounded, monotone ramp across the replaced region
v_step2 = np.full((8, 16), 160, np.uint8)
v_step2[:, 8] = 240
res = EdgeChromaFix(make_clip(vs.YUV420P8, W, H, [[y1, u420, v_step2]]), right=14, size=4, kernel=core.resize.Bilinear)
_, _, V0 = get_planes(res)
check("420: step spreads as bounded monotone ramp (Bilinear)", np.all(V0[:, 9:] >= 160) and np.all(V0[:, 9:] <= 240) and bool(np.all(np.diff(V0[4, 9:].astype(int)) >= 0)), f"row: {V0[4]}")
check("420: kept region incl. step col exact", np.array_equal(V0[:, :9], v_step2[:, :9]))

# uniform chroma: constant planes stay constant
res = EdgeChromaFix(make_clip(vs.YUV420P8, W, H, [[y1, u420, np.full((8, 16), 240, np.uint8)]]), right=14, size=4)
_, _, V1u = get_planes(res)
check("420: uniform V preserved exactly", np.all(V1u == 240))

# ================================================================ 410P8
res = EdgeChromaFix(make_clip(vs.YUV410P8, W, H, [[y1, u410, np.full((4, 8), 160, np.uint8)]]), right=14, size=4)
Y0, U0, V0 = get_planes(res)
check("410: format preserved", res.format.name == "YUV410P8")
check("410: V uniform result", np.all(V0 == 160))
check("410: U untouched (V-only default)", np.all(U0 == 100))

# ================================================================ 422P8 (right=3 luma -> 2 chroma cols)
v_step = np.full((16, 16), 160, np.uint8)
v_step[:, 15] = 240
res = EdgeChromaFix(make_clip(vs.YUV422P8, W, H, [[y1, u422, v_step]]), right=3, size=4)
Y0, U0, V0 = get_planes(res)
check("422: format preserved", res.format.name == "YUV422P8")
check("422: V kept exact", np.array_equal(V0[:, :14], v_step[:, :14]))
check("422: V replaced from kept 160s", np.all(V0[:, 14:] == 160), f"cols: {V0[8, 14:]}")
check("422: U untouched (V-only default)", np.all(U0 == 100))

# ================================================================ left side
v_stepL = np.full((16, 32), 160, np.uint8)
v_stepL[:, 0] = 240  # bad column at left edge
res = EdgeChromaFix(make_clip(vs.YUV444P8, W, H, [[y1, u_flat, v_stepL]]), left=4, size=4)
Y0, U0, V0 = get_planes(res)
check("left: V col0 stretched from col4", V0[8, 0] == 160, f"got {V0[8, 0]}")
check("left: V kept region exact", np.array_equal(V0[:, 4:], v_stepL[:, 4:]))
check("left: Y untouched", np.array_equal(Y0, y1))

# ================================================================ corner (all sides, 420, 32x32)
y_in = np.full((32, 32), 235, np.uint8)
u_in = np.full((16, 16), 100, np.uint8)
v_in = np.full((16, 16), 160, np.uint8)
res = EdgeChromaFix(make_clip(vs.YUV420P8, 32, 32, [[y_in, u_in, v_in]]), left=8, top=8, right=8, bottom=8, size=4)
Y0, U0, V0 = get_planes(res)
check("corner: U untouched (V-only default)", np.all(U0 == 100))
check("corner: V uniform everywhere", np.all(V0 == 160), f"row4: {V0[4]}")
check("corner: Y untouched", np.array_equal(Y0, y_in))
check("corner: format preserved", res.format.name == "YUV420P8")

# ================================================================ 444P16
NEUT16 = 16384
v16a = np.full((16, 32), 24576, np.uint16)
v16b = np.full((16, 32), 45056, np.uint16)
y16 = np.full((16, 32), 10000, np.uint16)
u16 = np.full((16, 32), NEUT16, np.uint16)
res = EdgeChromaFix(make_clip(vs.YUV444P16, W, H, [[y16, u16, v16a], [y16, u16, v16b]]), right=14, size=4)
Y0, U0, V0 = get_planes(res, 0)
Y1, U1, V1 = get_planes(res, 1)
check("P16: format preserved", res.format.name == "YUV444P16")
check("P16: V kept region exact", np.array_equal(V0[:, :18], v16a[:, :18]))
check("P16: V frame1 edge exact", V1[8, 31] == 45056, f"got {V1[8, 31]}")
check("P16: V frame0 edge exact", V0[8, 31] == 24576, f"got {V0[8, 31]}")
check("P16: Y untouched", np.all(Y0 == 10000))
check("P16: U neutral", np.all(U0 == NEUT16))

# ================================================================ 444PS float
va = np.full((16, 32), 0.55, np.float32)
vb = np.full((16, 32), 1.0, np.float32)
yf = np.full((16, 32), 0.7, np.float32)
uf = np.full((16, 32), 0.5, np.float32)
res = EdgeChromaFix(make_clip(vs.YUV444PS, W, H, [[yf, uf, va], [yf, uf, vb]]), right=14, size=4)
Y0, U0, V0 = get_planes(res, 0)
Y1, U1, V1 = get_planes(res, 1)
check("PS: format preserved", res.format.name == "YUV444PS")
check("PS: V kept region", np.allclose(V0[:, :18], 0.55, atol=1e-5))
check("PS: V frame1 edge exact", np.isclose(V1[8, 31], 1.0, atol=1e-5), f"got {V1[8, 31]}")
check("PS: V frame0 edge exact", np.isclose(V0[8, 31], 0.55, atol=1e-5), f"got {V0[8, 31]}")
check("PS: Y untouched", np.allclose(Y0, 0.7, atol=1e-6))

# ================================================================ zero args
same = EdgeChromaFix(src, right=0, size=4)
check("zero args: same clip returned", same is src)

# ================================================================ 4K 420 smoke
res = EdgeChromaFix(
    make_clip(vs.YUV420P8, 3840, 2160, [[np.zeros((2160, 3840), np.uint8), np.full((1080, 1920), 144, np.uint8), np.full((1080, 1920), 160, np.uint8)]]),
    right=1, size=4,
)
check("4K: right=1 works (snaps to 1 chroma col)", res.width == 3840 and res.format.name == "YUV420P8")

# ================================================================ errors
expect_error("RGB rejected", lambda: EdgeChromaFix(core.std.BlankClip(width=8, height=8, format=vs.RGB24)), "YUV")
expect_error("GRAY rejected", lambda: EdgeChromaFix(core.std.BlankClip(width=8, height=8, format=vs.GRAY8)), "YUV")
tiny444 = make_clip(vs.YUV444P8, 8, 8, [[np.zeros((8, 8), np.uint8), np.zeros((8, 8), np.uint8), np.zeros((8, 8), np.uint8)]])
expect_error("negative right", lambda: EdgeChromaFix(tiny444, right=-1), "non-negative")
expect_error("zero size", lambda: EdgeChromaFix(src, size=0), "positive integer")
expect_error("string right", lambda: EdgeChromaFix(src, right="14"), "non-negative")
tiny420 = make_clip(vs.YUV420P8, 8, 8, [[np.zeros((8, 8), np.uint8), np.zeros((4, 4), np.uint8), np.zeros((4, 4), np.uint8)]])
expect_error("single side overflow", lambda: EdgeChromaFix(tiny420, right=3, size=8), "not enough clean chroma")
expect_error("combined sides overflow", lambda: EdgeChromaFix(tiny420, left=1, right=2, size=8), "not enough clean chroma")
expect_error("planes=0 rejected", lambda: EdgeChromaFix(src, planes=0), "must only contain")
check("planes=2 (bare int) matches default", np.array_equal(get_planes(EdgeChromaFix(src, right=14, size=4, planes=2), 0)[2], get_planes(EdgeChromaFix(src, right=14, size=4), 0)[2]))
check("planes=2 as int fixes V only", np.array_equal(get_planes(EdgeChromaFix(src, right=14, size=4, planes=2), 0)[1], u_ramp))
expect_error("empty planes rejected", lambda: EdgeChromaFix(src, planes=[]), "must only contain")
expect_error("planes=[0] rejected", lambda: EdgeChromaFix(src, planes=[0]), "must only contain")
expect_error("planes=[1,2,3] rejected", lambda: EdgeChromaFix(src, planes=[1, 2, 3]), "must only contain")

print()
if failures:
    print(f"{len(failures)} FAILURES: {failures}")
    sys.exit(1)
print("ALL TESTS PASSED")
