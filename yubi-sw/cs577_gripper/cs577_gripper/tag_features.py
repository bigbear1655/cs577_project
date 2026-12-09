"""Convert camera-frame tag features to the physically shared tool TCP frame."""

import numpy as np

from .relative import rotation_to_vector, vector_to_rotation
from .transforms import compose


def tags_in_tcp(camera_features, tag_edge_metres, tcp_from_camera):
    """Convert rows of [xyz in tag lengths, rot6d, seen, age] per tag.

    Use the actual camera-to-TCP transform of the rig providing the image.
    Missing poses, visibility flags and age are preserved.
    """
    edges = np.asarray(tag_edge_metres, dtype=float)
    features = np.asarray(camera_features)
    if (edges.ndim != 1 or not edges.size or not np.isfinite(edges).all()
            or np.any(edges <= 0) or features.shape[-1] != 11 * len(edges)):
        raise ValueError("Expected one positive tag length per group of eleven features")
    rows = features.reshape(-1, len(edges), 11).copy()
    for index, edge in enumerate(edges):
        tag = rows[:, index]
        visible_pose = tag[:, 2] > 0
        if np.any(visible_pose):
            xyz, rotation = compose(tcp_from_camera, (
                tag[visible_pose, :3] * edge, vector_to_rotation(tag[visible_pose, 3:9], "rot6d"),
            ))
            tag[visible_pose, :3] = xyz
            tag[visible_pose, 3:9] = rotation_to_vector(rotation, "rot6d")
    return rows.reshape(features.shape)
