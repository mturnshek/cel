import cv2
import jax.numpy as np
import numpy as onp
import jax

from cellular_automaton import CellularAutomaton2D
from neighborhood import von_neumann

if __name__ == "__main__":
    # cells are [uint8, uint8, uint8] color vectors

    width = 1500 * 2
    height = 900 * 2
    grid = onp.zeros((height, width, 3), dtype="uint8")

    grid[(1 * height) // 3][(2 * width) // 3] = [0, 0, 255]
    grid[(1 * height) // 3][(1 * width) // 3] = [0, 0, 255]
    grid[(2 * height) // 3][(1 * width) // 2] = [0, 255, 0]

    # more points
    grid[(1 * height) // 3][(1 * width) // 2] = [255, 0, 0]
    grid[(2 * height) // 3][(2 * width) // 3] = [255, 0, 0]
    grid[(2 * height) // 3][(1 * width) // 3] = [255, 0, 0]

    grid = np.array(grid)

    blend_coefficient = 0.008

    # list of cells -> cell
    def shiva_rule(neighbors):
        center = neighbors[len(neighbors) // 2]
        
        # Convert neighbors to a JAX array if it's not already
        neighbors_array = np.array(neighbors)
        
        # Use the JAX array for average calculation
        avg_colors = np.average(neighbors_array, axis=0)
        color_add = (np.argmax(avg_colors, axis=0) + 1) % 3

        arise = jax.nn.one_hot(np.array([color_add], dtype="uint8"), 3)[0] * 255

        # Stack as JAX arrays
        to_average = np.stack([center, arise])
        weights = np.array([1.0 - blend_coefficient, blend_coefficient])
        
        updated_center = np.floor(
            np.average(
                to_average,
                axis=0,
                weights=weights,
            )
        )

        return np.array(updated_center, dtype="uint8")

    ca = CellularAutomaton2D(rule=shiva_rule, neighborhood=von_neumann(1), grid=grid)

    ca.step()
    while True:
        subsampled = ca.grid[::2, ::2]
        # multiply every value by 2 to make it more visible
        subsampled = np.clip(subsampled * 2, 0, 255)
        cv2.imshow("Shiva", onp.array(subsampled))
        ca.step(5)
        # make it run at 60fps
        cv2.waitKey(16)