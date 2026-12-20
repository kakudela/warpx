/* FCCEE-SHAT4
 *
 * Per-photon virtuality Q^2 of the equivalent (virtual) photons, used to
 * apply the upper limit Q^2 < s^/4 per collision as Guinea-Pig does
 * (pair_q2 = 2, its default; pairsCPP.cc, case 2).
 *
 * A virtual-photon species set with
 *     <vpho>.qed_virtual_photons_q2_max = shat4
 * carries a runtime real attribute "q2", the photon virtuality in units of
 * (m_e c)^2. Species without it (real photons, or virtual photons with the
 * default qed_virtual_photons_q2_max = me2) are treated as Q^2 = 0.
 *
 * License: BSD-3-Clause-LBNL
 */
#ifndef WARPX_VIRTUAL_PHOTON_Q2_H_
#define WARPX_VIRTUAL_PHOTON_Q2_H_

#include "Particles/MultiParticleContainer.H"
#include "Particles/WarpXParticleContainer.H"
#include "Utils/TextMsg.H"

#include <AMReX_ParmParse.H>
#include <AMReX_REAL.H>

#include <algorithm>
#include <array>
#include <string>
#include <vector>

namespace collision::binarycollision::virtualphotons
{

/** Name of the runtime attribute holding Q^2 / (m_e c)^2. */
inline constexpr char const* q2_attribute_name = "q2";

/** Runtime-attribute index of "q2" in a species, or -1 if it has none. */
inline int
q2RuntimeIndex (WarpXParticleContainer const& pc)
{
    std::vector<std::string> const names = pc.GetRealSoANames();
    auto const pos = std::find(names.begin(), names.end(), std::string(q2_attribute_name));
    if (pos == names.end()) { return -1; }
    return static_cast<int>(std::distance(names.begin(), pos)) - PIdx::nattribs;
}

/** Runtime-attribute indices of "q2" for the two species of a binary collision,
 * in the order of <collision_name>.species (-1 where absent). */
inline std::array<int, 2>
q2RuntimeIndices (std::string const& collision_name, MultiParticleContainer const* mypc)
{
    std::vector<std::string> species;
    amrex::ParmParse const pp_collision_name(collision_name);
    pp_collision_name.getarr("species", species);
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(species.size() == 2,
        "Collision " + collision_name + " must have exactly two species.");
    return {q2RuntimeIndex(mypc->GetParticleContainerFromName(species[0])),
            q2RuntimeIndex(mypc->GetParticleContainerFromName(species[1]))};
}

}

#endif // WARPX_VIRTUAL_PHOTON_Q2_H_
