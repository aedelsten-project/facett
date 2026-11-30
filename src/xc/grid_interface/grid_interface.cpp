// SPDX-FileCopyrightText: 2026 Ernst D. Larsson
// SPDX-License-Identifier: MIT

// The C side of grid_interface.h over IntegratorXX's spherical grid factory. No exception crosses the C boundary: an
// argument IntegratorXX refuses is GRID_INVALID_ARGUMENT. A size without a Lebedev-Laikov grid is checked here, since
// IntegratorXX returns zero points and weights for it.

#include "grid_interface.h"

#include <integratorxx/generators/spherical_factory.hpp>

#include <exception>

namespace {

using namespace IntegratorXX;

SphericalGridFactory::spherical_grid_ptr make_grid(size_t n_radial, double radial_scale, size_t n_angular,
                                                   int pruning) {
    if (n_radial == 0) return nullptr;
    if (quadrature_traits<LebedevLaikov<double>>::algebraic_order_by_npts(static_cast<int64_t>(n_angular)) < 0)
        return nullptr;
    const UnprunedSphericalGridSpecification unpruned(
        RadialQuad::TreutlerAhlrichs, TreutlerAhlrichsRadialTraits(n_radial, radial_scale), AngularQuad::LebedevLaikov,
        n_angular);
    switch (pruning) {
    case GRID_PRUNING_NONE:
        return SphericalGridFactory::generate_grid(unpruned);
    case GRID_PRUNING_TREUTLER_AHLRICHS:
        return SphericalGridFactory::generate_grid(create_pruned_spec(PruningScheme::Treutler, unpruned));
    default:
        return nullptr;
    }
}

} // namespace

extern "C" int grid_atom_size(size_t n_radial, size_t n_angular, int pruning, size_t* n_points) {
    try {
        const auto grid = make_grid(n_radial, 1.0, n_angular, pruning);
        if (!grid) return GRID_INVALID_ARGUMENT;
        *n_points = grid->npts();
        return GRID_OK;
    } catch (const std::exception&) {
        return GRID_INVALID_ARGUMENT;
    }
}

extern "C" int grid_atom_fill(size_t n_radial, double radial_scale, size_t n_angular, int pruning, size_t n_points,
                              double* points, double* weights) {
    try {
        const auto grid = make_grid(n_radial, radial_scale, n_angular, pruning);
        if (!grid) return GRID_INVALID_ARGUMENT;
        if (grid->npts() != n_points) return GRID_WRONG_SIZE;
        const auto& xyz = grid->points();
        const auto& w = grid->weights();
        for (size_t i = 0; i < n_points; ++i) {
            points[3 * i] = xyz[i][0];
            points[3 * i + 1] = xyz[i][1];
            points[3 * i + 2] = xyz[i][2];
            weights[i] = w[i];
        }
        return GRID_OK;
    } catch (const std::exception&) {
        return GRID_INVALID_ARGUMENT;
    }
}
