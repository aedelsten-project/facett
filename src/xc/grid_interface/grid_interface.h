// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// One atom's integration grid from IntegratorXX: the Treutler-Ahlrichs M4 radial quadrature (O. Treutler, R. Ahlrichs,
// J. Chem. Phys. 102, 346 (1995)) times Lebedev-Laikov angular quadratures, centred on the origin and not partitioned.
// The weights include the radial volume element, so they integrate a function over all space.

#ifndef FACETT_GRID_INTERFACE_H
#define FACETT_GRID_INTERFACE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// The angular quadrature on every radial shell.
enum GridPruning {
    // n_angular points on every shell.
    GRID_PRUNING_NONE = 0,
    // The Treutler-Ahlrichs scheme, shells counted from the nucleus: the first n_radial / 3 + 1 with the Lebedev-Laikov
    // grid of order 7 (26 points), up to shell n_radial / 2 + 1 with order 11 (50 points), the rest with n_angular.
    GRID_PRUNING_TREUTLER_AHLRICHS = 1,
};

enum GridStatus {
    GRID_OK = 0,
    // n_radial is zero, n_angular is not a Lebedev-Laikov size, or the pruning is unknown.
    GRID_INVALID_ARGUMENT = 1,
    // n_points is not the size of the grid asked for.
    GRID_WRONG_SIZE = 2,
};

// The number of points of the grid with these parameters, into *n_points.
int grid_atom_size(size_t n_radial, size_t n_angular, int pruning, size_t* n_points);

// The grid with radial scale factor radial_scale: points as n_points columns of (x, y, z) in bohr, column-major
// (3 * n_points values), and their weights (n_points values).
int grid_atom_fill(size_t n_radial, double radial_scale, size_t n_angular, int pruning, size_t n_points,
                   double* points, double* weights);

#ifdef __cplusplus
}
#endif

#endif
