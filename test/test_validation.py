import numpy as np
import pytest
import trimesh as tm
from potpourri3d import MeshHeatMethodDistanceSolver

from src.consts import HEAT_COEFFICIENT
from src.validation import validate_mesh, validate_no_branching, validate_seed, validate_stitch_size

# The minimal triangulation of the real projective plane - closed and manifold, but not orientable
PROJECTIVE_PLANE_FACES = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5], [0, 5, 1],
                                   [1, 2, 4], [2, 3, 5], [3, 4, 1], [4, 5, 2], [5, 1, 3]])


def _distance_field(mesh: tm.Trimesh, origin: int) -> np.ndarray:
    """ The geodesic distance field from a vertex, computed the same way as in compute_row_column_order """
    return MeshHeatMethodDistanceSolver(mesh.vertices, mesh.faces, t_coef=HEAT_COEFFICIENT).compute_distance(origin)


def _two_bump_sphere() -> tuple[tm.Trimesh, int]:
    """ A sphere with two bumps on its upper half, and the bottom vertex as a seed - the rows split around the bumps """
    sphere = tm.creation.icosphere(subdivisions=4)
    vertices = sphere.vertices.copy()
    for bump_center in np.array([[1, 0, 1], [-1, 0, 1]]) / np.sqrt(2):
        vertices += vertices * np.exp(-np.sum((vertices - bump_center) ** 2, axis=1) / 0.1)[:, None]

    return tm.Trimesh(vertices, sphere.faces, process=False), int(np.argmin(vertices[:, 2]))


@pytest.fixture
def sphere():
    """ An icosphere, a valid input mesh. """
    return tm.creation.icosphere(subdivisions=2)


def test_validate_mesh_valid(sphere):
    """ Test that a valid mesh passes and is returned unchanged """
    result = validate_mesh(sphere)

    np.testing.assert_array_equal(result.vertices, sphere.vertices)
    np.testing.assert_array_equal(result.faces, sphere.faces)


def test_validate_mesh_empty():
    """ Test that a mesh with no faces is rejected """
    with pytest.raises(ValueError, match="no faces"):
        validate_mesh(tm.Trimesh())


def test_validate_mesh_non_finite(sphere):
    """ Test that a mesh with a NaN vertex coordinate is rejected """
    vertices = sphere.vertices.copy()
    vertices[0, 0] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        validate_mesh(tm.Trimesh(vertices, sphere.faces, process=False))


def test_validate_mesh_unreferenced_vertex(sphere):
    """ Test that a mesh with a vertex that is not part of any face is rejected """
    vertices = np.vstack([sphere.vertices, [5, 5, 5]])

    with pytest.raises(ValueError, match="not part of any face"):
        validate_mesh(tm.Trimesh(vertices, sphere.faces, process=False))


def test_validate_mesh_degenerate_face(sphere):
    """ Test that a mesh with a zero area face is rejected """
    faces = np.vstack([sphere.faces, [0, 0, 1]])

    with pytest.raises(ValueError, match="degenerate"):
        validate_mesh(tm.Trimesh(sphere.vertices, faces, process=False))


def test_validate_mesh_open(sphere):
    """ Test that a mesh with a hole is rejected """
    with pytest.raises(ValueError, match="has holes"):
        validate_mesh(tm.Trimesh(sphere.vertices, sphere.faces[1:], process=False))


def test_validate_mesh_split_seam(sphere):
    """ Test that a closed mesh whose faces do not share vertices is rejected as having duplicate seam vertices """
    split_vertices = sphere.vertices[sphere.faces].reshape(-1, 3)
    split_faces = np.arange(len(split_vertices)).reshape(-1, 3)

    with pytest.raises(ValueError, match="duplicate vertices"):
        validate_mesh(tm.Trimesh(split_vertices, split_faces, process=False))


def test_validate_mesh_non_manifold_vertex():
    """ Test that two tetrahedra touching at a single vertex are rejected """
    tetrahedron = tm.Trimesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
                             process=False)
    # the second tetrahedron is the first one mirrored through vertex 0, sharing it
    vertices = np.vstack([tetrahedron.vertices, -tetrahedron.vertices[1:]])
    faces = np.vstack([tetrahedron.faces, np.where(tetrahedron.faces == 0, 0, tetrahedron.faces + 3)[:, ::-1]])

    with pytest.raises(ValueError, match="non-manifold"):
        validate_mesh(tm.Trimesh(vertices, faces, process=False))


def test_validate_mesh_multiple_components(sphere):
    """ Test that two disjoint spheres are rejected """
    other = sphere.copy()
    other.apply_translation([5, 0, 0])

    with pytest.raises(ValueError, match="2 connected components"):
        validate_mesh(tm.util.concatenate(sphere, other))


def test_validate_mesh_inverted(sphere):
    """ Test that a mesh with all of its normals pointing inwards is re-oriented """
    inverted = sphere.copy()
    inverted.invert()

    with pytest.warns(UserWarning, match="re-oriented"):
        result = validate_mesh(inverted)

    assert result.is_winding_consistent
    assert result.volume > 0
    assert inverted.volume < 0


def test_validate_mesh_inconsistent_winding(sphere):
    """ Test that a mesh with a single flipped face is re-oriented """
    faces = sphere.faces.copy()
    faces[0] = faces[0, ::-1]

    with pytest.warns(UserWarning, match="re-oriented"):
        result = validate_mesh(tm.Trimesh(sphere.vertices, faces, process=False))

    assert result.is_winding_consistent
    assert result.volume > 0


def test_validate_mesh_non_orientable():
    """ Test that a closed manifold but non-orientable mesh is rejected """
    vertices = np.random.default_rng(0).random((6, 3))

    with pytest.raises(ValueError, match="not orientable"):
        validate_mesh(tm.Trimesh(vertices, PROJECTIVE_PLANE_FACES, process=False))


@pytest.mark.parametrize("seed", [0, 161])
def test_validate_seed_valid(sphere, seed):
    """ Test that seeds within the vertex index range pass (the icosphere has 162 vertices) """
    validate_seed(sphere, seed)


@pytest.mark.parametrize("seed", [-1, 162, 1000])
def test_validate_seed_out_of_range(sphere, seed):
    """ Test that seeds outside the vertex index range are rejected (the icosphere has 162 vertices) """
    with pytest.raises(ValueError, match="not a vertex"):
        validate_seed(sphere, seed)


def test_validate_stitch_size_valid():
    """ Test that a positive stitch size passes """
    validate_stitch_size(0.04)


@pytest.mark.parametrize("stitch_size", [0, -0.04, np.inf, np.nan])
def test_validate_stitch_size_invalid(stitch_size):
    """ Test that non-positive and non-finite stitch sizes are rejected """
    with pytest.raises(ValueError, match="positive finite"):
        validate_stitch_size(stitch_size)


def test_validate_no_branching_sphere():
    """ Test that the distance field on a sphere does not branch """
    sphere = tm.creation.icosphere(subdivisions=3)

    validate_no_branching(sphere, _distance_field(sphere, 0), 0)


def test_validate_no_branching_torus():
    """ Test that the saddles of the distance field on a torus are reported as branching """
    torus = tm.creation.torus(major_radius=2.0, minor_radius=0.7)

    with pytest.raises(NotImplementedError, match="saddle points"):
        validate_no_branching(torus, _distance_field(torus, 0), 0)


def test_validate_no_branching_two_bumps():
    """ Test that a genus 0 mesh whose distance field has two maxima is reported as branching """
    mesh, seed = _two_bump_sphere()

    with pytest.raises(NotImplementedError, match="saddle points"):
        validate_no_branching(mesh, _distance_field(mesh, seed), seed)

