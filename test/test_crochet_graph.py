import numpy as np
import pytest
import trimesh as tm

from src.crochet_graph import calculate_crochet_graph_vertices


def test_calculate_crochet_graph_vertices_too_few_rows():
    """ Test that a stitch size that fits fewer than MIN_ROWS rows on the mesh is rejected """
    mesh = tm.creation.icosphere(subdivisions=1)
    row_order = np.linspace(0, 0.1, len(mesh.vertices))
    column_order = np.linspace(0, 1, len(mesh.vertices))

    with pytest.raises(ValueError, match="too large"):
        calculate_crochet_graph_vertices(mesh, row_order, column_order, 0.04)
