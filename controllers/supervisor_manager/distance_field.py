"""Wall-aware geodesic distance field to the goal.

Computed once per episode from the actual wall geometry: a 60x60 free-space
grid (walls inflated by the robot radius), Dijkstra from the goal cell.
Unlike straight-line distance, d_geo(x) is the length of the shortest
collision-free path from x to the goal, so its negative is a potential whose
difference rewards progress along the wall-aware shortest path.

The field is shared by all agents (the same map/goal) and is only used to
shape the training reward; observations stay the same local 22-dim vector.
"""

import heapq
import math

import numpy as np


class GoalDistanceField:
    def __init__(
        self,
        size=60,
        half_extent=1.0,
        robot_radius=0.038,
    ):
        self.size = int(size)
        self.half_extent = float(half_extent)
        self.cell_size = 2.0 * self.half_extent / self.size
        self.robot_radius = float(robot_radius)

        self.free_mask = np.ones((self.size, self.size), dtype=bool)
        self.dist_grid = np.full((self.size, self.size), np.inf, dtype=np.float32)
        self.goal = np.array([0.0, 0.9], dtype=np.float64)

    # ------------------------------------------------------------------ setup
    def reset(self, walls=None, goal=(0.0, 0.9)):
        """walls: list of (x, y, yaw, half_x, half_y); goal: (gx, gy)."""
        self.goal = np.array(goal, dtype=np.float64)
        self._build_free_mask(walls or [])
        self._compute()

    def _build_free_mask(self, walls):
        xs = -self.half_extent + (np.arange(self.size) + 0.5) * self.cell_size
        X, Y = np.meshgrid(xs, xs)
        limit = self.half_extent - self.robot_radius
        free = (np.abs(X) <= limit) & (np.abs(Y) <= limit)

        inflation = self.robot_radius + 0.5 * self.cell_size
        for wx, wy, yaw, half_x, half_y in walls:
            c, s = math.cos(yaw), math.sin(yaw)
            rel_x = X - wx
            rel_y = Y - wy
            local_x = c * rel_x + s * rel_y
            local_y = -s * rel_x + c * rel_y
            blocked = (np.abs(local_x) <= half_x + inflation) & (
                np.abs(local_y) <= half_y + inflation
            )
            free &= ~blocked
        self.free_mask = free

    def _cell(self, x, y):
        col = int((float(x) + self.half_extent) / self.cell_size)
        row = int((float(y) + self.half_extent) / self.cell_size)
        col = min(max(col, 0), self.size - 1)
        row = min(max(row, 0), self.size - 1)
        return row, col

    def _nearest_free(self, row, col, radius=3):
        if self.free_mask[row, col]:
            return row, col
        for r in range(1, radius + 1):
            r0, r1 = max(row - r, 0), min(row + r + 1, self.size)
            c0, c1 = max(col - r, 0), min(col + r + 1, self.size)
            for rr in range(r0, r1):
                for cc in range(c0, c1):
                    if self.free_mask[rr, cc]:
                        return rr, cc
        return None

    # ------------------------------------------------------------------ dijkstra
    def _compute(self):
        size = self.size
        dist = np.full((size, size), np.inf, dtype=np.float32)

        grow, gcol = self._cell(self.goal[0], self.goal[1])
        goal_cell = self._nearest_free(grow, gcol)
        if goal_cell is None:
            self.dist_grid = dist
            return
        grow, gcol = goal_cell
        dist[grow, gcol] = 0.0
        heap = [(0.0, grow, gcol)]

        cost = self.cell_size
        cost_diag = self.cell_size * math.sqrt(2.0)

        while heap:
            d, row, col = heapq.heappop(heap)
            if d > dist[row, col] + 1e-9:
                continue
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = row + dr, col + dc
                    if nr < 0 or nr >= size or nc < 0 or nc >= size:
                        continue
                    if not self.free_mask[nr, nc]:
                        continue
                    if dr != 0 and dc != 0:
                        # Do not cut through wall corners.
                        if not (
                            self.free_mask[row + dr, col]
                            and self.free_mask[row, col + dc]
                        ):
                            continue
                        nd = d + cost_diag
                    else:
                        nd = d + cost
                    if nd < dist[nr, nc] - 1e-9:
                        dist[nr, nc] = nd
                        heapq.heappush(heap, (nd, nr, nc))

        self.dist_grid = dist

    # ------------------------------------------------------------------ query
    def distance(self, x, y):
        """Geodesic distance (m) from world point (x, y) to the goal."""
        row, col = self._cell(x, y)
        if not self.free_mask[row, col]:
            cell = self._nearest_free(row, col)
            if cell is not None:
                row, col = cell
        value = float(self.dist_grid[row, col])
        if not math.isfinite(value):
            # Disconnected/blocked cell: fall back to straight-line distance.
            value = float(math.hypot(float(x) - self.goal[0], float(y) - self.goal[1]))
        return value

    def distances(self, points):
        """Geodesic distances for an (N, 2) array of world points."""
        points = np.asarray(points, dtype=np.float64)
        return np.array(
            [self.distance(p[0], p[1]) for p in points], dtype=np.float64
        )

    def reachable(self, x, y):
        """True if the free grid cell containing (x, y) connects to the goal."""
        row, col = self._cell(x, y)
        if not self.free_mask[row, col]:
            cell = self._nearest_free(row, col)
            if cell is None:
                return False
            row, col = cell
        return bool(math.isfinite(float(self.dist_grid[row, col])))

    def in_free_cell(self, x, y):
        """True if (x, y) itself lies in a free (non-inflated-wall) grid cell."""
        row, col = self._cell(x, y)
        return bool(self.free_mask[row, col])
