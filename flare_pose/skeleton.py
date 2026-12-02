"""COCO-17 keypoint layout used throughout the pipeline."""

KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
NUM_KEYPOINTS = 17

L_SHO, R_SHO, L_HIP, R_HIP = 5, 6, 11, 12

# Index permutation that swaps every left joint with its right counterpart.
FLIP_PERM = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]

# Groups that pose estimators tend to swap independently (e.g. only the legs
# get swapped when the dancer is upside down). Each entry lists (left, right) pairs.
SWAP_GROUPS = {
    "face": [(1, 2), (3, 4)],
    "arms": [(5, 6), (7, 8), (9, 10)],
    "legs": [(11, 12), (13, 14), (15, 16)],
}

SKELETON_EDGES = [
    (5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4),
]
