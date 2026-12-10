# Self-test report

date: 2026-11-24T13:04:39

- PASS - extract_frames.py present and unmodified (md5)
- PASS - test_pairs.py present and unmodified (md5)
- PASS - python test_pairs.py (provided self-check)
- PASS - python extract_frames.py --help
- PASS - pipeline uses OpenCV only for I/O, colour conversion, drawing
- PASS - 81 tests

```
self-check downscaled 1.5x :  313 correct of  327 (96%)
self-check downscaled 2.0x :  335 correct of  349 (96%)
self-check downscaled 3.0x :  242 correct of  270 (90%)
self-check rotated 15 deg  :  277 correct of  293 (95%)
self-check rotated 30 deg  :  281 correct of  304 (92%)
self-check rotated 90 deg  :  231 correct of  257 (90%)
A clear majority correct on every line means the transforms are right.
```
