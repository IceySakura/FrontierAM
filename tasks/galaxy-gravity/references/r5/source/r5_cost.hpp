// Cost model constants of the r5 reference, fitted by least squares (relative error) on 399 fixed-(p, theta) runs over
// the 21 public snapshots (CALIBRATION.md); orders 7, 9 and 11 are geometric means of their even neighbours.
#pragma once

namespace r5 {
constexpr double ALPHA = 0.70;                 // target CPU = ALPHA x GALAXY_CPU_LIMIT_S
constexpr double T0 = 0.0243;                  // seconds per call
constexpr double PER_PARTICLE[7] = {1.408e-07, 2.342e-07, 3.897e-07, 5.612e-07, 8.083e-07, 1.192e-06, 1.757e-06};   // seconds per particle, p = 6..12
constexpr double M2L[7] = {6.026e-07, 9.083e-07, 1.369e-06, 1.999e-06, 2.92e-06, 4.137e-06, 5.862e-06};          // seconds per mutual M2L, p = 6..12
constexpr double P2P = 1.684e-9;               // seconds per direct pair
constexpr double WALK = 3.9e-9;                // seconds per counted M2L in the four counting walks (fitted on the 21 runs at alpha 0.65)
}  // namespace r5
