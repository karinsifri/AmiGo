import warnings

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
import trimesh as tm

from src.branching import find_saddle_points, get_vertex_sign_changes
from src.consts import EPSILON


# trimesh's untyped @cache_decorator makes PyCharm read mesh.body_count as a method, so it flags the code after it
# noinspection PyUnreachableCode
def validate_mesh(mesh: tm.Trimesh) -> tm.Trimesh:
    """ Check that a mesh is a valid input for the pipeline - a closed, manifold, connected and orientable triangle mesh.

    The checks run in order, since each one relies on the ones before it (e.g. the manifold check expects a watertight
    mesh, and orienting the mesh requires it to be closed). A consistently wound mesh whose normals point inwards, or
    one with only some of its faces flipped, is fixed with a warning rather than rejected.

    Args:
        mesh: a Trimesh object, expected to be loaded without processing so that its vertices match the input file

    Returns:
        The input mesh if it is already consistently oriented outwards, otherwise a re-oriented copy of it

    Raises:
        ValueError: if the mesh is empty, has non-finite or unreferenced vertices, has degenerate faces, is not
            watertight, has non-manifold vertices, has more than one connected component, or is not orientable
    """
    if len(mesh.faces) == 0:
        raise ValueError("The mesh has no faces")

    if not np.isfinite(mesh.vertices).all():
        raise ValueError("The mesh has vertices with non-finite coordinates")

    unreferenced = np.bincount(mesh.faces.ravel(), minlength=len(mesh.vertices)) == 0
    if unreferenced.any():
        raise ValueError(f"The mesh has {np.count_nonzero(unreferenced)} vertices that are not part of any face")

    degenerate = mesh.area_faces <= EPSILON * mesh.area
    if degenerate.any():
        raise ValueError(f"The mesh has {np.count_nonzero(degenerate)} degenerate (zero area) faces")

    if not mesh.is_watertight:
        raise ValueError("The mesh is not watertight - it must be a closed surface. If the mesh looks closed, it may "
                         "contain duplicate vertices along a seam that should be merged")

    non_manifold_count = _count_non_manifold_vertices(mesh)
    if non_manifold_count > 0:
        raise ValueError(f"The mesh has {non_manifold_count} non-manifold vertices")

    if mesh.body_count != 1:
        raise ValueError(f"The mesh has {mesh.body_count} connected components, expected a single one")

    if not mesh.is_winding_consistent or mesh.volume < 0:
        mesh = mesh.copy()
        mesh.fix_normals()
        if not mesh.is_winding_consistent:
            raise ValueError("The mesh is not orientable")
        warnings.warn("The mesh faces were inconsistently oriented or pointed inwards, re-oriented them outwards")

    return mesh


def validate_seed(mesh: tm.Trimesh, seed: int) -> None:
    """ Check that a seed is the index of a vertex of the mesh.

    Args:
        mesh: a Trimesh object
        seed: the seed vertex index

    Raises:
        ValueError: if the seed is not in the range of the mesh vertex indices
    """
    if not 0 <= seed < len(mesh.vertices):
        raise ValueError(f"Seed {seed} is not a vertex of the mesh, expected an index in [0, {len(mesh.vertices) - 1}]")


def validate_stitch_size(stitch_size: float) -> None:
    """ Check that a stitch size is a positive finite number.

    Args:
        stitch_size: the spacing between sampled stitch points

    Raises:
        ValueError: if the stitch size is not positive or not finite
    """
    if not np.isfinite(stitch_size) or stitch_size <= 0:
        raise ValueError(f"Stitch size must be a positive finite number, received {stitch_size}")


def validate_no_branching(mesh: tm.Trimesh, distance_field: np.ndarray, origin: int) -> None:
    """ Check that the distance field from the seed point does not branch, as branching meshes are not supported yet.

    A single crochet graph can only cover the mesh when the isolines of the distance field never split or merge, meaning
    the field has no saddle points, and its only extrema are the seed point (the minimum) and a single maximum, which
    will be the last row.

    Args:
        mesh: a closed Trimesh object
        distance_field ((v,), float): the geodesic distance from the seed point to every vertex of the mesh
        origin: the index of the seed vertex

    Raises:
        NotImplementedError: if the distance field has saddle points, or extrema other than the seed and one maximum
    """
    saddle_count = np.count_nonzero(find_saddle_points(mesh, distance_field))
    if saddle_count > 0:
        raise NotImplementedError(f"Branching meshes are not supported yet: the distance field from seed {origin} has "
                                  f"{saddle_count} saddle points")

    extrema = np.flatnonzero(get_vertex_sign_changes(mesh, distance_field) == 0)
    if len(extrema) != 2 or origin not in extrema:
        raise NotImplementedError(f"Branching meshes are not supported yet: the distance field from seed {origin} has "
                                  f"extrema at vertices {extrema.tolist()}, expected only the seed and a single "
                                  f"maximum")


def _count_non_manifold_vertices(mesh: tm.Trimesh) -> int:
    """ Count the vertices whose incident faces do not form a single fan.

    On a watertight mesh every edge is shared by exactly two faces, but a vertex can still be pinched - two cones
    touching at their tips, for example. To find these, every face corner is a node in a graph, and two corners are
    connected when they sit on the same vertex and their faces share an edge through it. A manifold vertex has all of
    its corners in a single connected component, so the mesh is vertex-manifold exactly when the number of components
    equals the number of vertices.

    Expects a watertight mesh with no unreferenced vertices.

    Args:
        mesh: a Trimesh object

    Returns:
        The number of extra fans around the vertices of the mesh - 0 for a vertex-manifold mesh
    """
    num_corners = mesh.faces.size
    face_a, face_b = mesh.face_adjacency.T

    corner_pairs = []
    for shared_vertex in mesh.face_adjacency_edges.T:
        corner_a = 3 * face_a + np.argmax(mesh.faces[face_a] == shared_vertex[:, None], axis=1)
        corner_b = 3 * face_b + np.argmax(mesh.faces[face_b] == shared_vertex[:, None], axis=1)
        corner_pairs.append(np.stack([corner_a, corner_b]))
    corner_pairs = np.hstack(corner_pairs)

    corner_graph = sp.coo_matrix((np.ones(corner_pairs.shape[1]), corner_pairs), shape=(num_corners, num_corners))
    num_fans, _ = connected_components(corner_graph, directed=False)

    return num_fans - len(mesh.vertices)
