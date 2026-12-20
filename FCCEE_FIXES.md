# FCC-ee fixes to WarpX (FCCEE-SCRAPE-FIX, FCCEE-LUMI-FIX, FCCEE-SHAT4)

Changes made for the FCC-ee beam-beam studies, on branch `fccee-sync`
(rebased onto upstream `BLAST-WarpX/warpx` development, 2026-11-18). Every
edit site carries a searchable label:

    FCCEE-SCRAPE-FIX   Source/Particles/ParticleBoundaryBuffer.cpp
    FCCEE-LUMI-FIX     Source/Diagnostics/ReducedDiags/DifferentialLuminosity.cpp
    FCCEE-SHAT4        Source/Particles/Collision/BinaryCollision/ (branch fccee-shat4)

`grep -rn "FCCEE-" Source` lists them all.

## Virtuality cutoff Q^2 < s^/4 (FCCEE-SHAT4, branch `fccee-shat4`)

A new option, not a bug fix. Off by default, so existing cards are unchanged.
Set on each virtual-photon species:

    vpho1.qed_virtual_photons_q2_max = shat4     # default: me2

WarpX integrates the equivalent-photon spectrum up to Q^2 = m_e^2 and never
assigns a Q^2. Guinea-Pig's default (pair_q2 = 2) samples Q^2 per photon up to
E^2 and rejects a pair if either photon has Q^2 > s^/4. With `shat4`:

1. `PhysicalParticleContainer.cpp`: the species gets a runtime attribute `q2`,
   Q^2 / (m_e c)^2.
2. `VirtualPhotonCreation.cpp`: photons come from two (x, Q^2) regions, as in
   Guinea-Pig `mequiv` case 6 (without its helicity factor):
   Q^2 in [x^2 m^2, m^2] (unchanged) and Q^2 in [m^2, E^2] with x flat in ln x.
   The rate grows from (alpha/pi) ln^2(1/x_min) to
   (alpha/pi) ln(1/x_min) [ln(1/x_min) + ln(E^2/m^2)], about 2x at the Z.
   With the beam-size effect on, the displacement uses the stored Q^2.
3. `LinearBreitWheeler/`: the collision is rejected if either photon has
   Q^2 > (E_coll/2)^2 = s^/4. Species without `q2` count as Q^2 = 0.
4. `LinearCompton/`: photons with Q^2 > m_e^2 are skipped, so radiative Bhabha
   scattering is identical for `me2` and `shat4`.
5. `VirtualPhotonQ2.H`: shared helper to find the `q2` attribute.

Every photon with Q^2 <= m_e^2 always passes the cut (s^/4 >= m_e^2), so the
`me2` pairs are a subset of the `shat4` pairs. Expected (EPA, x << 1):
LL x1.23, BH x1.07-1.15, BW x1.00 relative to `me2`; sigma_LL 16.3 mb vs 13.3 mb.

## Luminosity diagnostic (FCCEE-LUMI-FIX)

Upstream (#6819, #7100) already removed the out-of-range `continue` that
desynchronised the pair cursors, clamps the flux radicand at zero, and adds an
unbinned `total_luminosity` column. Three problems remain there and are fixed
here:

1. `amrex::Gpu::streamSynchronize()` after each box. The kernel captured device
   pointers of per-box locals (cell bins, independent-pair helper) that were
   freed while it could still be running; with several boxes this gave
   non-finite, negative and run-to-run varying luminosities at fixed seed.
2. Particles flagged `Invalid` (already scraped) are skipped; the pair cursors
   are advanced at the top of the loop so this `continue` keeps them in step.
3. Pairs whose Mandelstam s rounds to <= 0 are not binned (NaN E_com).

## Boundary scraping (FCCEE-SCRAPE-FIX)

---

## 0. Technical context

**Language.** C++20 (upstream requires it as of late 2026). WarpX is a compiled C++ code built on the AMReX
adaptive-mesh library; the QED physics comes from PICSAR. Our build is
`WarpX_COMPUTE=CUDA`, so the particle loops are compiled as CUDA device code
and run on the GPU. This is why the edited functions carry AMReX's portability
macros:

- `AMREX_GPU_HOST_DEVICE` — compile this for both CPU and GPU.
- `AMREX_FORCE_INLINE` — inline it; these run once per particle in an inner loop.
- `amrex::Real` — the grid/field floating-point type (double in our build).
- `amrex::ParticleReal` — the particle floating-point type (double in our build).
- `0._rt`, `0._prt` — literal suffixes for those two types, from
  `using namespace amrex::literals`.

Because this is compiled code, **any edit here requires a rebuild** before it
takes effect: `sbatch build_warpx.sbatch` (incremental, a few minutes for one
file plus the link).

**Data layout.** Particles are stored struct-of-arrays. `dst.m_rdata[PIdx::x][i]`
means "field x, particle i". `PIdx::x/y/z` are positions, `PIdx::ux/uy/uz` are
momenta. Runtime-added attributes (the scraping fields) live in
`m_runtime_rdata` / `m_runtime_idata`, indexed by the `*_index` members.

**Where this code sits in the timestep.** From `Source/Evolve/WarpXEvolve.cpp`:

    OneStep(cur_time, dt, step);      // push particles, solve fields, collisions
    cur_time += dt;                   // <-- clock advances HERE
    ...
    HandleParticlesAtBoundaries(step, cur_time, num_moved);
        -> ParticleBoundaryBuffer::gatherParticlesFromDomainBoundaries(mypc, cur_time)

Two consequences that drive everything below:

1. The out-of-bounds check runs **after** a full position push, so a particle
   flagged as outside sits up to one step's flight beyond the wall.
   For our card, `c*dt = 0.52 mm`.
2. The `cur_time` handed to the scraper is the **end-of-step** time, not the
   start. Getting this backwards was the cause of the timing bug.

**What "scraping" is.** `boundary.particle_lo/hi = Absorbing` means a particle
that leaves the domain is removed from the simulation. Before removal it is
copied into a per-wall buffer (one buffer per wall, hence the
`particles_at_xlo/`, `particles_at_yhi/` ... folders in the output). That copy is
never pushed again; it is written to `particles_out` at the next flush. Nothing
is "confined" -- the particle had already left; the scraping only decides what
gets recorded about its departure.

---

## 1. The three problems

1. **Overshot exit positions.** The recorded position was wherever the last push
   landed, up to 0.52 mm past the wall, not on it.
2. **Wrong crossing time.** `deltaTimeScraped` was hardcoded to `0`, and
   `timeScraped` used a formula that assumed `cur_time` was start-of-step. The
   result was one full `dt` too large -- 1219 records in a test run had
   `timeScraped > stop_time`, which is physically impossible.
3. **Duplicate records.** One push can carry a particle past two (or three)
   walls at once. Each wall scraped its own copy, so corner-crossers appeared
   twice, each copy pinned to a different wall and therefore outside the other.

---

## 2. Change sites

### Site 1 (line 30) -- new free function `WallCrossingAge`

```cpp
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real WallCrossingAge (amrex::ParticleReal pos_dim,
                             amrex::ParticleReal u_dim,
                             amrex::Real wall_pos) noexcept
{
    if (u_dim == 0._prt) { return 0._rt; }
    return static_cast<amrex::Real>((pos_dim - wall_pos) / u_dim);
}
```

Returns "how long ago the particle crossed this wall", up to a per-particle
scale factor. Larger value = crossed earlier.

The trick: it divides by the **momentum**, not the velocity. Converting momentum
to velocity multiplies by a factor (`1/gamma` for massive particles, `c/|u|` for
photons) that is **identical on all three axes of a given particle**, so it
cancels whenever two axes are compared against each other. That is why this
function needs no mass and no photon special-case. The values are only ever
compared, never used as an absolute time.

The `u_dim == 0` guard avoids a division by zero and returns the lowest
priority.

### Site 2 (line 43) -- `IsOutsideDomainBoundary`, the predicate

This decides which particles a given wall claims. `m_idim` is the axis
(0=x, 1=y, 2=z), `m_iside` is 0=low, 1=high. The scraper loops over all six
walls and instantiates this once per wall.

Unchanged first test:

```cpp
const bool outside_mine = (m_iside == 0) ? (p.pos(m_idim) <  m_plo[m_idim])
                                         : (p.pos(m_idim) >= m_phi[m_idim]);
if (!outside_mine) { return 0; }
```

New, under `#if defined(WARPX_DIM_3D)` (line 61): before claiming the particle,
check whether some *other* wall was crossed earlier.

```cpp
const amrex::Real my_age = WallCrossingAge(p.pos(m_idim), u[m_idim], my_wall);

for (int d = 0; d < 3; ++d) {
    if (d == m_idim) { continue; }
    // skip axes the particle is still inside on
    const amrex::Real age_d = WallCrossingAge(p.pos(d), u[d], wall_d);
    if (age_d > my_age || (age_d == my_age && d < m_idim)) { return 0; }
}
```

**The design property that matters:** every wall runs this identical computation
on identical data, so exactly one of them returns 1. No communication between
wall passes is needed, and duplicates cannot be produced in the first place --
as opposed to being cleaned up afterwards. The tie-break
`(age_d == my_age && d < m_idim)` makes the outcome deterministic when two
crossings compute as exactly equal, so a particle can never be claimed twice
nor fall through unclaimed.

Physically: the particle left the box at the **first** wall it reached. The
later "crossings" never happened -- they are an artifact of WarpX pushing an
already-departed particle in a straight line through the corner.

### Site 3 (line 240) -- two new members on `CopyAndTimestamp`

```cpp
amrex::Real m_wall_pos;       // coordinate of the crossed wall plane
amrex::ParticleReal m_mass;   // species mass, to turn momentum into velocity
```

### Site 4 (line 263) -- the rewind and the crossing time

Runs once per scraped particle, after its full state has been copied into the
buffer. Replaces two original lines that kept the overshot position and set
`deltaTimeScraped = 0`. Guarded to `#if defined(WARPX_DIM_3D)`.

**(a) read the overshot state.** Position = where the push landed; momentum =
unchanged by the position push, so it still describes that straight-line
segment.

**(b) recover the velocity using WarpX's own pusher:**

```cpp
amrex::ParticleReal vx = 0._prt, vy = 0._prt, vz = 0._prt;
UpdatePosition(vx, vy, vz, ux, uy, uz, 1.0_rt, m_mass);
```

`UpdatePosition` does `position += v*dt`. Starting from zero over unit time
leaves exactly `v`. This is deliberate: it inherits WarpX's exact velocity
conventions, including the separate massless-photon branch, so the rewind can
never disagree with how the particle was actually moved. Hand-writing
`v = u/gamma` would be wrong for photons.

**(c) measure the overshoot as a time:**

```cpp
dt_overshoot = (pos_dim - m_wall_pos) / v_dim;      // distance / speed
dt_overshoot = amrex::Clamp(dt_overshoot, 0._rt, m_dt);
```

Only the axis normal to the wall matters. The clamp enforces the physical fact
that the crossing happened within the last step, guarding against
floating-point edge cases.

**(d) the rewind -- the actual "stopping on the wall":**

```cpp
UpdatePosition(xp, yp, zp, ux, uy, uz, -dt_overshoot, m_mass);
```

The same pusher with **negative** time, replaying the straight-line motion
backwards by exactly the overshoot. The normal coordinate cancels algebraically
onto the plane:

    pos_new = pos - v*(pos - wall)/v = pos - (pos - wall) = wall

and the two in-plane coordinates are carried back along the particle's true
slanted trajectory to where it actually pierced the wall -- not merely projected
sideways.

This is exact relative to WarpX's own dynamics. The only assumption (constant
velocity across the step) is the same assumption the position push itself
makes, so the rewind inverts precisely the operation that was performed.

**(e) the time:**

```cpp
dst.m_runtime_rdata[m_delta_index][dst_i] = dt_overshoot;
dst.m_runtime_rdata[m_time_index][dst_i]  = m_cur_time - dt_overshoot;
```

`m_cur_time` is end-of-step (see section 0), i.e. the time of the overshot
position. The crossing was `dt_overshoot` earlier. The original form,
`m_cur_time + (m_dt - dt_overshoot)`, adds an offset measured *from the start of
the step* to a base time that is the *end* of the step -- hence one full `dt`
too large.

**(f) non-3D fallback.** RZ / 2D / 1D keep the original behaviour verbatim
(position unchanged, `deltaTimeScraped = 0`), because those geometries use
different coordinates -- RZ stores (r, z, theta), so a Cartesian straight-line
rewind would be wrong. `amrex::ignore_unused(m_wall_pos, m_mass)` marks the two
members as intentionally unused there.

### Site 5 (line 594) -- the call site

```cpp
const amrex::Real wall_pos = (iside == 0) ? plo[idim] : phi[idim];
amrex::filterAndTransformParticles(ptile_buffer, ptile, predicate,
    CopyAndTimestamp{..., idim, iside, wall_pos, pc.getMass()},
    0, dst_index);
```

The enclosing loop already iterates `idim`/`iside` and holds the domain corners
`plo`/`phi` (from `geom.ProbLoArray()`/`ProbHiArray()`, i.e. the input deck's
`geometry.prob_lo/hi`), so the wall coordinate is a one-liner. Low side -> low
corner, high side -> high corner.

### Site 6 (line 152) -- embedded-boundary harmonisation (UNCOMMITTED, UNTESTED)

```cpp
dst.m_runtime_rdata[m_delta_index][dst_i] = dt_fraction*m_dt;
dst.m_runtime_rdata[m_time_index][dst_i]  = m_cur_time - dt_fraction*m_dt;
```

The embedded-boundary scraper finds its crossing by bisection rather than
algebra, but had the same one-`dt` time error, and stored the *complement* of
our `deltaTimeScraped` -- so the same field meant opposite things depending on
which boundary scraped the particle. This makes both paths agree.

Not exercised by our runs (no embedded boundaries in the FCC-ee setup), so it is
reasoned-correct but unvalidated by data.

---

## 3. Conventions

**Units.** Everything is SI, as WarpX stores and writes it: positions in metres,
momenta in kg m/s, times in seconds. The openPMD output carries a `unitSI`
attribute on every dataset (all 1.0 here, since WarpX writes SI natively).

**Time reference.** `timeScraped` is an absolute simulation time in seconds, in
[0, stop_time]. `deltaTimeScraped` is the sub-step rollback: how long **before
the end of the step** the crossing happened, in [0, dt]. The two are related by

    timeScraped = (end-of-step time) - deltaTimeScraped

so `deltaTimeScraped` near 0 means the particle crossed right at the end of the
step, and near `dt` means right at the start.

**Which wall.** Recorded two ways: implicitly by which `particles_at_*` folder
the record lands in, and explicitly in the `nx, ny, nz` outward-normal fields.

**Scope.** The rewind and the first-wall-wins logic are 3D-only by construction
(`#if defined(WARPX_DIM_3D)`). Our production build is 3D. Other geometries fall
through to the original upstream behaviour.

---

## 4. Verification

Measured on a full production run (~600k scraped macroparticles, single A30 GPU):

| property                                | before      | after            |
|-----------------------------------------|-------------|------------------|
| max distance from the wall plane         | ~0.5 mm     | 4.6e-20 m        |
| `deltaTimeScraped`                       | always 0    | in [0, dt]       |
| records with `timeScraped > stop_time`   | 1219        | 0                |
| duplicate records (corner-crossers)      | 846         | 0                |
| unique ids vs total records              | 604661/605507 | 604661/604661  |

A separate before/after comparison confirmed the fixes change only *what is
recorded*, not the physics: the number of beam macroparticles reaching the
y-walls was 130948 before and 130152 after (0.6%, consistent with run-to-run
seed variation). What changed is that those particles used to be spread from the
wall out to 500 um, and now all land exactly on the plane.

---

## 5. State

Committed on `fccee-dev`, pushed to `kakudela/warpx`:

    eba5f8443  Scrape domain-boundary particles exactly on the boundary plane
    bd95505f9  Fix one-dt offset in scraped crossing time; add change markers
    dbbfc6dcd  Scrape each particle only at the first wall it crossed

Uncommitted in the working tree: the embedded-boundary harmonisation (site 6).
Not yet compiled or run.

Deliberately not done:

- No test added under `Examples/Tests/`. An upstream PR would need one asserting
  that scraped particles land on the wall and that `timeScraped <= stop_time`.
- Non-3D geometries untouched.
- The analysis-side `dedup_corner_crossers()` in `analysis.py` is now a no-op
  for new runs, but is kept as a regression check and because older archived
  output still contains duplicates.
