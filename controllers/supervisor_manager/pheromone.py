"""Wall-aware pheromone field.

The field lives on a 2-D grid. Wall cells are blocked, so pheromone can only
propagate through free cells (geodesic distance), and the gradient at a free
cell never points through a wall.

Each source contributes

    A_j(t) / (1 + (d_geo / L)^2)

where d_geo is the shortest free-space path distance to the source and

    A_j(t) = max(A_j0 * exp(-(t - t_j) / tau), A_min)

The Cauchy tail keeps a long-range signal, the amplitude floor keeps it from
disappearing, and the grid geodesic respects walls.
"""

import heapq
import math

import numpy as np


class PheromoneField:
    def __init__(
        self,
        size=60,
        half_extent=1.0,
        length_scale=0.35,
        time_constant=600.0,
        min_amplitude=0.02,
        max_sources=2000,
        robot_radius=0.038,
        refresh_every=20,
    ):
        self.size = int(size)
        self.half_extent = float(half_extent)
        self.cell_size = 2.0 * self.half_extent / self.size
        self.length_scale = float(length_scale)
        self.time_constant = float(time_constant)
        self.min_amplitude = float(min_amplitude)
        self.max_sources = int(max_sources)
        self.robot_radius = float(robot_radius)
        self.refresh_every = int(refresh_every)

        self.free_mask = np.ones((self.size, self.size), dtype=bool)
        self.field_grid = np.zeros((self.size, self.size), dtype=np.float32)
        self.dist_grid = np.full((self.size, self.size), np.inf, dtype=np.float32)
        self.amp_grid = np.zeros((self.size, self.size), dtype=np.float32)

        self.sources = []  # (row, col, amplitude0, birth_step)
        self.step = 0
        self.last_recompute = -10**9
        self.dirty = True

    # ------------------------------------------------------------------ setup
    def reset(self, walls=None):
        """walls: list of (x, y, yaw, half_x, half_y)."""
        self.sources = []
        self.step = 0
        self.last_recompute = -10**9
        self.dirty = True
        self.dist_grid.fill(np.inf)
        self.amp_grid.fill(0.0)
        self.field_grid.fill(0.0)
        self._build_free_mask(walls or [])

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

    # ------------------------------------------------------------------ time / deposits
    def tick(self):
        self.step += 1
        if self.step - self.last_recompute >= self.refresh_every:
            self.dirty = True

    def deposit(self, x, y, amplitude):
        row, col = self._cell(x, y)
        cell = self._nearest_free(row, col)
        if cell is None:
            return
        row, col = cell
        if len(self.sources) >= self.max_sources:
            drop = max(1, self.max_sources // 4)
            self.sources = self.sources[drop:]
        self.sources.append((row, col, float(amplitude), float(self.step)))
        self.dirty = True

    def deposit_path(self, path, amplitude_start, amplitude_end, stride=5):
        """Deposit a path with a goalward amplitude ramp.

        The start of the successful trajectory is weak; the end (near the
        goal) is strong. This makes the pheromone concentration increase
        toward the goal, so followers move along the trail in the right
        direction instead of toward the nearest waypoint.
        """
        if not path:
            return
        points = path[:: max(1, int(stride))]
        count = len(points)
        if count == 0:
            return
        if count == 1:
            amplitudes = [float(amplitude_end)]
        else:
            amplitudes = np.linspace(
                float(amplitude_start), float(amplitude_end), count
            )
        for (x, y), amplitude in zip(points, amplitudes):
            self.deposit(x, y, float(amplitude))

    def _effective_amplitude(self, amplitude0, birth_step):
        age = max(0.0, self.step - birth_step)
        return max(
            amplitude0 * math.exp(-age / self.time_constant), self.min_amplitude
        )

    # ------------------------------------------------------------------ field
    def _recompute(self):
        size = self.size
        field = np.zeros((size, size), dtype=np.float32)
        heap = []

        for row, col, amplitude0, birth in self.sources:
            if not self.free_mask[row, col]:
                continue
            value = self._effective_amplitude(amplitude0, birth)
            if value > field[row, col] + 1e-9:
                field[row, col] = value
                heapq.heappush(heap, (-value, row, col, value, 0.0))

        cost = self.cell_size
        cost_diag = self.cell_size * math.sqrt(2.0)
        inv_l2 = 1.0 / (self.length_scale * self.length_scale)

        while heap:
            neg_field, row, col, source_amp, distance = heapq.heappop(heap)
            current = -neg_field
            if current < field[row, col] - 1e-9:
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
                        nd = distance + cost_diag
                    else:
                        nd = distance + cost

                    new_field = source_amp / (1.0 + nd * nd * inv_l2)
                    if new_field > field[nr, nc] + 1e-9:
                        field[nr, nc] = new_field
                        heapq.heappush(
                            heap, (-new_field, nr, nc, source_amp, nd)
                        )

        self.field_grid = field
        self.last_recompute = self.step
        self.dirty = False

    def field_and_gradient(self, x, y):
        """Return (concentration, ascent_dx, ascent_dy) at a world point."""
        if (
            self.dirty
            or self.step - self.last_recompute >= self.refresh_every
        ):
            self._recompute()

        row, col = self._cell(x, y)
        if not self.free_mask[row, col]:
            cell = self._nearest_free(row, col)
            if cell is None:
                return 0.0, 0.0, 0.0
            row, col = cell

        field = self.field_grid
        concentration = float(field[row, col])

        # One-sided differences next to walls: never look through a wall.
        if (
            col + 1 < self.size
            and col - 1 >= 0
            and self.free_mask[row, col + 1]
            and self.free_mask[row, col - 1]
        ):
            grad_x = (field[row, col + 1] - field[row, col - 1]) / (
                2.0 * self.cell_size
            )
        elif col + 1 < self.size and self.free_mask[row, col + 1]:
            grad_x = (field[row, col + 1] - field[row, col]) / self.cell_size
        elif col - 1 >= 0 and self.free_mask[row, col - 1]:
            grad_x = (field[row, col] - field[row, col - 1]) / self.cell_size
        else:
            grad_x = 0.0

        if (
            row + 1 < self.size
            and row - 1 >= 0
            and self.free_mask[row + 1, col]
            and self.free_mask[row - 1, col]
        ):
            grad_y = (field[row + 1, col] - field[row - 1, col]) / (
                2.0 * self.cell_size
            )
        elif row + 1 < self.size and self.free_mask[row + 1, col]:
            grad_y = (field[row + 1, col] - field[row, col]) / self.cell_size
        elif row - 1 >= 0 and self.free_mask[row - 1, col]:
            grad_y = (field[row, col] - field[row - 1, col]) / self.cell_size
        else:
            grad_y = 0.0

        norm = math.hypot(grad_x, grad_y)
        if norm < 1e-9:
            return concentration, 0.0, 0.0
        return concentration, grad_x / norm, grad_y / norm

    def total(self):
        return float(
            sum(
                self._effective_amplitude(amplitude0, birth)
                for _, _, amplitude0, birth in self.sources
            )
        )
