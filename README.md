# nalsaifunc

My Vapoursynth functions. 

## EdgeChromaFix

Fixes color distortion at the edges of the video (found on Hi8 tapes from some Sony camcorders) by cropping the bad chroma off and stretching the last good pixels of it. Luma is passed through untouched. (This will not work well with colored objects that appear only at the very edge.)

```python
EdgeChromaFix(clip, right=14, size=4, kernel=core.resize.Spline36, left=0, top=0, bottom=0, planes=(2,))
```

- `right`, `left`, `top`, `bottom`: width of the bad area at that edge, in actual image (luma) pixels. Any combination of edges can be fixed at once.
- `size`: width of the clean strip (in luma pixels) next to the bad area that gets stretched over it.
- `kernel`: resizer used to stretch the clean strip.
- `planes`: which chroma planes to fix — `2` (V, the default, matching the typical Sony Hi8 defect) or `[1, 2]` for both U and V.
- The clip must be YUV (any bit depth, any chroma subsampling from 4:4:4 down to 4:1:0); sizes are always given in image pixels and are converted to whole chroma samples automatically, snapping outward so the requested area is fully covered.
- Tests: `python tests/test_edgechromafix.py` (needs `vapoursynth` and `numpy`).

| original | fixed |
|-|-|
|![original](img/Image-diff-50167.png) |![fixed](img/Image-clip-50167.png)|
