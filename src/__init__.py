"""Panorama pipeline for the 2026-2 Computer Vision term project.

Every algorithmic step (filtering, Harris, SIFT detection/description, matching, DLT, RANSAC,
chaining, warping, blending) is implemented here with NumPy. OpenCV is used only for image/video
I/O, colour conversion and drawing, as Section 2.2 of the assignment allows.
"""
__version__ = "1.0.0"
