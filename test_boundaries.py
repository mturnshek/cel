import unittest

import jax.numpy as np
import numpy.testing as npt

from cellular_automaton import CellularAutomaton2D
from neighborhood import moore


def total(cells):
    return cells.sum(axis=0)


class BoundaryTests(unittest.TestCase):
    def test_default_wraps(self):
        ca = CellularAutomaton2D(total, moore(1), np.ones((2, 3, 1)))
        ca.step()
        npt.assert_array_equal(ca.grid[:, :, 0], [[9, 9, 9], [9, 9, 9]])

    def test_no_wrap(self):
        ca = CellularAutomaton2D(total, moore(1), np.ones((2, 3, 1)), cyclic=False)
        ca.step()
        npt.assert_array_equal(ca.grid[:, :, 0], [[4, 6, 4], [4, 6, 4]])

    def test_vector_padding_is_reapplied_each_step(self):
        ca = CellularAutomaton2D(total, moore(2), np.zeros((1, 1, 2)),
                                 cyclic=False, pad_cell=[1, 2])
        ca.step(2)
        npt.assert_array_equal(ca.grid, [[[48, 96]]])
