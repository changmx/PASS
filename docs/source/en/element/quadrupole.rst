Quadrupole
==========

This module describes the PASS quadrupole element **Quadrupole**, used to simulate the motion of charged particles in a quadrupole magnet. The quadrupole is the most fundamental focusing element in accelerators, providing linear focusing force through a gradient magnetic field.

The PASS quadrupole supports both **thick element** (``length > 0``) and **thin lens** (``length = 0``) modes. The thick element provides two tracking models: **drift-kick-drift-exact** (DKD-exact) uses the exact drift-kick-drift symplectic integration scheme, supporting both uniform (2nd-order) and yoshida4 (4th-order) symplectic integrators; **mat-kick-mat** (MKM, default) uses the exact linear transport matrix scheme, which is exact for a purely linear field with a single slice.

- Registration name: ``quadrupole``
- Key features:

  - Supports thin lens mode (``length = 0``, applies only a quadrupole kick)
  - Supports thick lens mode (``length > 0``, DKD-exact symplectic integration or MKM exact linear matrix)
  - Supports uniform (2nd-order leapfrog) and yoshida4 (4th-order Yoshida composition) integrators
  - Supports mat-kick-mat (MKM) model (exact linear transport matrix, including chromaticity)
  - MKM model handles k1+k1s combinations via rotational diagonalization
  - Supports normal quadrupole (``k1l``) and skew quadrupole (``k1sl``) and their combinations
  - Zero field (``k1l = k1sl = 0``) automatically degenerates to a pure drift
  - Chromaticity effects naturally introduced through exact drift
  - Supports aperture check

The fields below configure ``PASS.para.schema.elements.QuadrupoleItem``.
The key in ``Sequence.add(name, item)`` supplies the element name; it is not a configuration-model field.

Interface Parameters
--------------------

.. list-table::
   :header-rows: 1
   :widths: 17 21 12 9 12 29

   * - Python configuration field
     - JSON key
     - Type
     - Unit
     - Default
     - Description
   * - ``s``
     - ``S (m)``
     - ``float``
     - m
     - ``Required``
     - Longitudinal position of the element exit or zero-length action point.
   * - ``length``
     - ``Length (m)``
     - ``float``
     - m
     - ``0.0``
     - Element length (must be :math:`\ge 0`; :math:`= 0` for thin lens)
   * - ``k1l``
     - ``K1L``
     - ``float``
     - :math:`\text{m}^{-1}`
     - ``0.0``
     - Normal quadrupole integrated strength :math:`K_{1L}`, default 0
   * - ``k1sl``
     - ``K1SL``
     - ``float``
     - :math:`\text{m}^{-1}`
     - ``0.0``
     - Skew quadrupole integrated strength :math:`K_{1sL}`, default 0
   * - ``model``
     - ``Model``
     - ``str``
     - -
     - ``'adaptive'``
     - Physical model, options: ``adaptive`` (default ``mat-kick-mat``), ``drift-kick-drift-exact``, ``mat-kick-mat``
   * - ``f1``
     - ``F1 (m)``
     - ``float``
     - m
     - ``0.0``
     - Signed PTC/SAD quadrupole fringe integral; finite.
   * - ``f2``
     - ``F2 (m3)``
     - ``float``
     - :math:`\mathrm{m}^3`
     - ``0.0``
     - Signed PTC/SAD quadrupole fringe integral; finite.
   * - ``fringe``
     - ``FRINGE``
     - ``int``
     - —
     - ``0``
     - MAD-X bit selector; 2 enables intrinsic multipole end maps and 4 enables quadrupole F1/F2.
   * - ``frngmax``
     - ``FRNGMAX``
     - ``int``
     - —
     - ``2``
     - Maximum included pole order: 2 = quadrupole, 3 = sextupole, 4 = octupole.
   * - ``kill_ent_fringe``
     - ``KILL_ENT_FRINGE``
     - ``bool``
     - —
     - ``False``
     - Disable all enabled fringe maps at the physical entrance.
   * - ``kill_exi_fringe``
     - ``KILL_EXI_FRINGE``
     - ``bool``
     - —
     - ``False``
     - Disable all enabled fringe maps at the physical exit.
   * - ``num_slices``
     - ``Num slices``
     - ``int``
     - 1
     - ``1``
     - Number of slices, default 1 (effective only for thick lens)
   * - ``integrator``
     - ``Integrator``
     - ``str``
     - -
     - ``'adaptive'``
     - Integrator, options: ``adaptive`` (default ``uniform``), ``uniform``, ``yoshida4``
   * - ``aperture_type``
     - ``Aperture type``
     - ``str``
     - —
     - ``'off'``
     - Aperture type, default ``off``
   * - ``aperture_value``
     - ``Aperture value``
     - ``list``
     - m / rad
     - ``[]``
     - Aperture parameter values, default ``[]``

For time-dependent normal and skew strengths, set ``is_ramping=True`` and
``ramping_file="magnet_ramp.tfs"`` (JSON: ``Is ramping`` and ``Ramping file``).
See :doc:`magnet_ramping` for the TFS columns, units and entrance sampling.
Each nonempty bunch samples once at entry; its strengths remain fixed over
the entire element. Runtime nominal strengths retain the last executed
bunch entrance values, with field errors kept separate. The same page
documents ``update_strengths``.

.. _en-straight-magnet-fringe:

Physical entrance and exit fringe maps
--------------------------------------

Quadrupole, Sextupole, Octupole and thick Multipole support intrinsic
normal/skew multipole fringe maps. Quadrupole additionally supports the
PTC/SAD ``F1`` and ``F2`` maps. These are signed field-profile integrals in
metres and cubic metres, respectively; they are not entrance/exit angles.

``FRINGE`` is an integer from 0 to 7 using the MAD-X bit convention:
bit value 2 enables intrinsic multipole fringes, bit value 4 enables the
quadrupole ``F1/F2`` branch, and bit value 1 has no effect on these straight
magnets. Thus 0 disables both, 2 enables intrinsic fringes, 4 enables only
``F1/F2``, and 6 enables both. The default is 0, preserving transport without
fringe maps. Nonzero ``F1/F2`` alone does not enable that branch.

``FRNGMAX`` is the highest included pole order of the intrinsic branch:
1 denotes dipole, 2 quadrupole, 3 sextupole, and 4 octupole. It defaults to 2
and must be a positive integer. It limits which magnetic components enter
the map, not the power of transverse amplitude retained in a Taylor series.
It does not disable the separate ``F1/F2`` branch. Use ``FRNGMAX=3`` to
include sextupole fringes and ``FRNGMAX=4`` to include octupole fringes.
Dipole components enter the combined multipole fringe map; a standalone
dipole uses ``SBend``. As in PTC, a multipole containing only the dipole
order has no intrinsic straight-magnet fringe map.

The entrance map, body and exit map execute in that order in the magnet's
local aligned frame. Fringe maps run once per physical end, independently
of the number of numerical slices or Yoshida substeps. ``KILL_ENT_FRINGE``
and ``KILL_EXI_FRINGE`` suppress both enabled branches at the corresponding
end. Fringe maps use the same entrance-sampled nominal strengths as the
body, including enabled absolute normal/skew field errors. Their body
gradients are obtained from the integrated strengths divided by the
physical length. An active nonzero fringe therefore requires a positive
length; a zero-length integrated kick does not define that gradient.

The maps preserve the particle momentum magnitude and update the
longitudinal time coordinate consistently with the transverse canonical
map. CPU and GPU use the same model. The body integration accuracy must
still be checked separately; for comparisons with exact PTC transport use
``model="drift-kick-drift-exact"`` and verify slice convergence.

At entry, the intrinsic map precedes ``F1/F2``; at exit, ``F1/F2`` precedes
the intrinsic map. The ``F1`` coefficient reverses sign between the two
ends, whereas the ``F2`` coefficient keeps its sign. For ``TIME=TRUE``, the
MAD-X PTC's external canonical coordinates corresponding to PASS
:math:`(z,\delta)` are

.. math::

   t=z/\beta_0,\qquad
   P_T=\frac{\sqrt{1+\beta_0^2\delta(2+\delta)}-1}{\beta_0}.

PTC's internal time coordinate has the opposite sign, :math:`ct=-z/\beta_0`.

The implementation follows the `PTC intrinsic fringe map
<https://github.com/MethodicalAcceleratorDesign/MAD-X/blob/5.09.03/libs/ptc/src/Sh_def_kind.f90#L4492-L4597>`_
and `PTC quadrupole fringe map
<https://github.com/MethodicalAcceleratorDesign/MAD-X/blob/5.09.03/libs/ptc/src/Sh_def_kind.f90#L5070-L5121>`_.

PASS uses the element's explicit ``FRINGE`` bits. In PTC, the separate
global ``PTC_SETSWITCH,FRINGE=TRUE`` also enables intrinsic multipole
fringes even when the element bit is absent. PASS sequence import therefore
computes PTC optics with ``PTC_SETSWITCH,TIME=TRUE,FRINGE=FALSE`` and preserves
the imported element parameters. This global setting preserves the existing
bend edge/fringe model and explicit quadrupole ``FRINGE=6``; straight magnets without enabled
element bits have no intrinsic fringe. Use the same global setting and
element flags for independent PTC tracking. To retain a global ``FRINGE=TRUE``
in an external script, explicitly suppress both ends of magnets whose
fringes should be disabled. Standard MAD-X ``TWISS`` does not implement
the PTC/SAD ``F1/F2`` branch.

Usage Examples
--------------

Thick Lens Normal Quadrupole
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: json

   {
       "QF1": {
           "S (m)": 10.0,
           "Command": "Quadrupole",
           "Length (m)": 0.5,
           "K1L": 0.2,
           "Num slices": 5,
           "Integrator": "yoshida4",
           "Aperture type": "off"
       }
   }

Focusing quadrupole (:math:`K_{1L} > 0`), length 0.5 m, 5 slices, 4th-order symplectic integration.

MKM Model Quadrupole
~~~~~~~~~~~~~~~~~~~~

.. code-block:: json

   {
       "QF1": {
           "S (m)": 10.0,
           "Command": "Quadrupole",
           "Length (m)": 0.5,
           "K1L": 0.2,
           "Model": "mat-kick-mat",
           "Num slices": 1,
           "Aperture type": "off"
       }
   }

For the pure linear field in this example, one MKM matrix segment solves the paraxial equations. Field errors and internal space charge require separate convergence checks.

Thin Lens Quadrupole
~~~~~~~~~~~~~~~~~~~~

.. code-block:: json

   {
       "QF2": {
           "S (m)": 20.0,
           "Command": "Quadrupole",
           "Length (m)": 0.0,
           "K1L": 0.3,
           "Aperture type": "off"
       }
   }

Zero-length quadrupole, applying only the :math:`K_{1L}` thin lens kick, no finite-length body transport; see the lattice chromaticity discussion belows.

Defocusing Quadrupole
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: json

   {
       "QD1": {
           "S (m)": 30.0,
           "Command": "Quadrupole",
           "Length (m)": 0.4,
           "K1L": -0.15,
           "Num slices": 1,
           "Integrator": "uniform",
           "Aperture type": "off"
       }
   }

Defocusing quadrupole (:math:`K_{1L} < 0`), horizontal defocusing, vertical focusing.

Skew Quadrupole
~~~~~~~~~~~~~~~

.. code-block:: json

   {
       "QS1": {
           "S (m)": 40.0,
           "Command": "Quadrupole",
           "Length (m)": 0.3,
           "K1L": 0.0,
           "K1SL": 0.1,
           "Num slices": 1,
           "Integrator": "uniform",
           "Aperture type": "off"
       }
   }

Pure skew quadrupole (:math:`K_{1L} = 0`, :math:`K_{1sL} \neq 0`), producing :math:`x`-:math:`y` coupling.

Normal + Skew Quadrupole Combination
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: json

   {
       "QFS1": {
           "S (m)": 50.0,
           "Command": "Quadrupole",
           "Length (m)": 0.5,
           "K1L": 0.2,
           "K1SL": 0.05,
           "Num slices": 3,
           "Integrator": "yoshida4",
           "Aperture type": "circle",
           "Aperture value": [0.04]
       }
   }

Combined quadrupole with both normal and skew components (simulating installation rotation error), with a circular aperture check.

Equivalent Representation with Rotation Angle
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A normal quadrupole with :math:`K_{1L} = 0.2` rotated by angle :math:`\theta = 0.01` rad is equivalent to:

.. math::

  K_{1L}' = K_{1L} \cos 2\theta \approx 0.2 \times 0.9998 = 0.19996

.. math::

  K_{1sL}' = K_{1L} \sin 2\theta \approx 0.2 \times 0.02 = 0.004

.. code-block:: json

   {
       "QF_rot": {
           "S (m)": 60.0,
           "Command": "Quadrupole",
           "Length (m)": 0.5,
           "K1L": 0.19996,
           "K1SL": 0.004,
           "Num slices": 1,
           "Integrator": "uniform"
       }
   }

Coordinate Convention
---------------------

Use the continuous longitudinal coordinate in :ref:`en-longitudinal-reference`.
:math:`T_b` is the ideal reference particle passage time at this position, not a measured bunch-centroid time.
The local-map symbols :math:`\beta_0` and :math:`P_0` refer to the current bunch reference.
:math:`p_x=P_x/P_0` is normalized momentum, not a trajectory slope.

For zero normal and skew strengths, both CPU and GPU use the exact drift,
including when ``mat-kick-mat`` is selected. In the nonzero-field matrix model,
the path-length excess :math:`\Delta\ell=\ell-L` is accumulated separately.
With :math:`r=-\gamma_0^{-2}\delta(2+\delta)/(1+\delta)^2`, the equivalent
longitudinal update is
:math:`\Delta z=-\Delta\ell-(L+\Delta\ell)r/(\sqrt{1+r}+1)`.
This preserves small high-energy velocity and path corrections without changing
the matrix model's paraxial approximation or momentum normalization.

PASS uses normalized curvilinear coordinates. The six-dimensional phase-space variables are :math:`(x, p_x, y, p_y, z, \delta)`:

.. list-table::
  :header-rows: 1
  :widths: 15 20 65

  * - Variable
    - Symbol
    - Definition
  * - ``x``
    - :math:`x`
    - Horizontal offset (relative to the reference orbit)
  * - ``px``
    - :math:`p_x`
    - Normalized horizontal momentum, :math:`p_x = P_x / P_0`
  * - ``y``
    - :math:`y`
    - Vertical offset
  * - ``py``
    - :math:`p_y`
    - Normalized vertical momentum, :math:`p_y = P_y / P_0`
  * - ``z``
    - :math:`\zeta`
    - Longitudinal coordinate, :math:`z=\zeta=\beta_b c(T_b-t_i)`
  * - ``dp``
    - :math:`\delta`
    - Relative momentum deviation, :math:`\delta = P / P_0 - 1`

where :math:`P_0` is the reference particle momentum, :math:`\beta_0 = v_0 / c` is the reference particle normalized velocity, :math:`s` is the arc length along the reference orbit, and :math:`t` is time.

The longitudinal momentum component is defined as:

.. math::

  p_z = \sqrt{(1+\delta)^2 - p_x^2 - p_y^2}

Charge-to-mass ratio factor:

.. math::

  \chi = \frac{q}{q_0} \cdot \frac{m_0}{m}

For a beam of identical particle species, :math:`\chi = 1`.

Quadrupole Field and Normalized Strength
----------------------------------------

The magnetic field of a quadrupole magnet is linearly distributed in the transverse plane. In complex notation:

.. math::

  B_y + i B_x = (G + i G_s)(x + i y)

where :math:`G` is the normal quadrupole gradient and :math:`G_s` is the skew quadrupole gradient. Expanding:

.. math::

  B_y = G \cdot x - G_s \cdot y

.. math::

  B_x = G \cdot y + G_s \cdot x

The normalized quadrupole strength is defined as:

.. math::

  K_1 = \frac{q_0 G}{P_0}

.. math::

  K_{1s} = \frac{q_0 G_s}{P_0}

The integrated strength is:

.. math::

  K_{1L} = K_1 \cdot L, \qquad K_{1sL} = K_{1s} \cdot L

where :math:`L` is the magnet length. In PASS, the user directly specifies :math:`K_{1L}` (``k1l``) and :math:`K_{1sL}` (``k1sl``); for thick lenses, :math:`K_1 = K_{1L} / L` and :math:`K_{1s} = K_{1sL} / L` are solved internally.

Overall Tracking Flow
---------------------

Depending on the magnet length, the quadrupole has two tracking modes:

**Thin lens mode** (:math:`L = 0`)

::

  ====== Thin lens (length = 0) ======

  Single quadrupole kick Kick(K1L, K1sL)
  [Position unchanged, momentum jump only]

**Thick lens mode** (:math:`L > 0`)

DKD-exact model:

::

  ====== Thick lens DKD-exact (length > 0) ======

  Slice 1 → Slice 2 → ... → Slice N
  (Each slice: Drift(ds/2) → Kick(ds) → Drift(ds/2))

  where ds = L / N

  If K1L = 0 and K1sL = 0: degenerates to a single exact drift Drift(L)

MKM model:

::

  ====== Thick lens mat-kick-mat (length > 0) ======

  Slice 1 → Slice 2 → ... → Slice N
  (Each slice: M(ds), exact linear transport matrix)

  For pure k1 + k1s (no higher-order multipoles): M(L) = M(ds)^N
  One matrix segment solves the pure linear-field model; added field errors or internal space charge still require split-step convergence checks.

The complete map is:

Thin lens:

.. math::

  \mathcal{M}_{\text{thin}} = \text{Kick}(K_{1L}, K_{1sL})

Thick lens (N slices):

.. math::

  \mathcal{M}_{\text{thick}} = \left[\mathcal{M}_{\text{DKD}}(\Delta s)\right]^N

where the DKD map for each slice is:

.. math::

  \mathcal{M}_{\text{DKD}}(\Delta s) = D\!\left(\frac{\Delta s}{2}\right) \circ K(\Delta s) \circ D\!\left(\frac{\Delta s}{2}\right)

.. note::

  - Thin lens mode does not change the particle position coordinates :math:`(x, y, z)`, only applies momentum kicks
  - Chromaticity effects in thick lens mode are naturally introduced through the :math:`p_z` expression in exact drift (see chromaticity section)
  - When :math:`K_{1L} = 0` and :math:`K_{1sL} = 0`, the thick lens degenerates to a pure drift, avoiding meaningless empty kick loops

Physical Derivation
--------------------

Hamiltonian
~~~~~~~~~~~

In the Cartesian coordinate system (quadrupole has no curvature, :math:`h = 0`), the quadrupole Hamiltonian is:

.. math::

  H_{\text{quad}} = \frac{p_\tau}{\beta_0} - \sqrt{(1+\delta)^2 - p_x^2 - p_y^2} + \frac{\chi}{2}\left(K_1 x^2 - K_1 y^2 + 2 K_{1s} x y\right)

Splitting it into the propagation part (exact drift :math:`H_D`) and the kick part (:math:`H_K`):

.. math::

  H_D = \frac{p_\tau}{\beta_0} - \sqrt{(1+\delta)^2 - p_x^2 - p_y^2}

.. math::

  H_K = \frac{\chi}{2}\left(K_1 x^2 - K_1 y^2 + 2 K_{1s} x y\right)

where :math:`H_D` is the exact drift Hamiltonian (preserving the :math:`p_z` square root without small-momentum expansion), and :math:`H_K` is the quadrupole kick. This is the standard **split-operator** method: the Hamiltonian is split into analytically solvable parts, maps are applied separately, and then combined into a symplectic integrator.

Exact Drift Map D
~~~~~~~~~~~~~~~~~

The Hamilton's equations of the propagation part give the exact drift:

.. math::

  p_z = \sqrt{(1+\delta)^2 - p_x^2 - p_y^2}

.. math::

  x \leftarrow x + \frac{p_x}{p_z} \cdot L_D

.. math::

  y \leftarrow y + \frac{p_y}{p_z} \cdot L_D

.. math::

  \zeta \leftarrow \zeta + L_D \cdot \left(1 - \frac{\beta_0}{\beta} \cdot \frac{1+\delta}{p_z}\right)

where :math:`L_D` is the drift length, and :math:`\beta` is the particle's actual normalized velocity:

.. math::

  \beta = \frac{(1+\delta) \, \beta_0 \gamma_0}{\sqrt{1 + \left[(1+\delta) \, \beta_0 \gamma_0\right]^2}}

.. note::

  The meaning of "exact": the drift part preserves the exact square root :math:`p_z = \sqrt{(1+\delta)^2 - p_x^2 - p_y^2}` without small-momentum expansion :math:`p_x \ll 1`. The approximation lies only in separating the propagation part from the kick part (split-operator method). This formula is identical to the exact drift in the Drift element and the SBend element.

Quadrupole Kick Map K
~~~~~~~~~~~~~~~~~~~~~

The kick part is a thin lens map (position unchanged, momentum jump only). From Hamilton's equations :math:`\dot{p}_x = -\partial H / \partial x`, :math:`\dot{p}_y = -\partial H / \partial y`:

.. math::

  \Delta p_x = -\chi K_1 L_K \cdot x + \chi K_{1s} L_K \cdot y

.. math::

  \Delta p_y = +\chi K_1 L_K \cdot y + \chi K_{1s} L_K \cdot x

where :math:`L_K` is the kick effective length.

Physical meaning of each term:

.. list-table::
  :header-rows: 1
  :widths: 30 15 55

  * - Term
    - Source
    - Physical Meaning
  * - :math:`-\chi K_1 L_K \cdot x`
    - :math:`\frac{\chi K_1 x^2}{2}`
    - Horizontal normal quadrupole focusing (focusing when :math:`K_1 > 0`, defocusing when :math:`K_1 < 0`)
  * - :math:`+\chi K_1 L_K \cdot y`
    - :math:`-\frac{\chi K_1 y^2}{2}`
    - Vertical normal quadrupole defocusing (opposite to horizontal)
  * - :math:`+\chi K_{1s} L_K \cdot y`
    - :math:`\chi K_{1s} x y`
    - Skew quadrupole horizontal coupling kick
  * - :math:`+\chi K_{1s} L_K \cdot x`
    - :math:`\chi K_{1s} x y`
    - Skew quadrupole vertical coupling kick

For thin lens mode, :math:`L_K = 1`, using the integrated strengths :math:`K_{1L}` and :math:`K_{1sL}` directly. For DKD mode, :math:`L_K = \Delta s`, using :math:`K_1 \Delta s` and :math:`K_{1s} \Delta s`.

.. note::

  A normal quadrupole (:math:`K_1 > 0`) focuses in the horizontal direction and defocuses in the vertical direction. This is a direct result of the quadrupole field :math:`B_y = G \cdot x`: particles deviating from the axis experience a force proportional to their offset, with a restoring force (focusing) in the horizontal direction and a repulsive force (defocusing) in the vertical direction. To achieve focusing in both directions simultaneously, focusing quadrupoles (F) and defocusing quadrupoles (D) must be alternately arranged, i.e., the FODO structure.

  A skew quadrupole (:math:`K_{1s} \neq 0`) rotates the focusing action by :math:`\pi / 4`, producing :math:`x`-:math:`y` coupling. In practice, it is often used for coupling correction or simulating installation rotation errors.


Uniform Integrator (2nd-order symplectic)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each slice uses the drift-kick-drift (DKD) structure, i.e., 2nd-order leapfrog:

.. math::

  S_2(\Delta s) = D\!\left(\frac{\Delta s}{2}\right) \circ K(\Delta s) \circ D\!\left(\frac{\Delta s}{2}\right)

The per-slice error is :math:`O(\Delta s^3)`, and the global error is :math:`O(\Delta s^2)`. A 2nd-order symplectic integrator where every step is a canonical transformation.


yoshida4 Integrator (4th-order symplectic)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A 4th-order symplectic map is constructed by composing three 2nd-order DKD steps [Yoshida 1990]:

.. math::

  S_4(\Delta s) = S_2(z_1 \Delta s) \circ S_2(z_0 \Delta s) \circ S_2(z_1 \Delta s)

where the Yoshida coefficients are:

.. math::

  z_1 = \frac{1}{2 - 2^{1/3}} \approx 1.3512

.. math::

  z_0 = 1 - 2 z_1 \approx -1.7024

.. note::

  :math:`z_0 < 0` means the middle step is a backward tracking (the drift and kick "lengths" are negative). This is a mathematical requirement of the Yoshida composition method and is fully self-consistent in the symplectic map group. The per-slice error is :math:`O(\Delta s^5)`, and the global error is :math:`O(\Delta s^4)`.

Integrator Selection Recommendations:

.. list-table::
  :header-rows: 1
  :widths: 25 20 55

  * - Scenario
    - Recommended Integrator
    - Reason
  * - Fast simulation
    - uniform
    - 2 drifts + 1 kick per slice, low computational cost
  * - High-precision simulation
    - yoshida4
    - 4th-order accuracy, but 6 drifts + 3 kicks per slice
  * - With space charge
    - uniform + more slices
    - Space charge uses its independently configured Num kicks; external Yoshida substeps do not multiply PIC calls

Chromaticity Effects
--------------------

Chromaticity describes the dependence of the particle tune on the momentum deviation :math:`\delta`. The PASS DKD-exact model naturally introduces chromaticity through the exact drift's :math:`p_z` expression, without any additional treatment.

Physical Mechanism
~~~~~~~~~~~~~~~~~~

In DKD integration, the drift uses the exact expression :math:`p_z = \sqrt{(1+\delta)^2 - p_x^2 - p_y^2}`, while the kick in :math:`(x, p_x)` space is :math:`\Delta p_x = -\chi K_1 \Delta s \cdot x` (not divided by :math:`1+\delta`).

Transforming to :math:`(x, x')` space (where :math:`x' = p_x / (1+\delta)`), the equivalent focusing strength automatically becomes:

.. math::

  K_{1,\text{eff}} = \frac{K_1}{1+\delta}

This is the physical origin of the natural chromaticity :math:`Q'_x = -\frac{1}{4\pi}\oint \beta_x K_1 \, ds`. No explicit division is needed in the code—the exact drift's :math:`p_z` expression automatically accomplishes this.

Thin lenses and lattice chromaticity
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A zero-length quadrupole adds no flight length and applies
:math:`\Delta p_x=-K_{1L}x`. This normalized momentum map has no explicit
:math:`\delta` factor, but the paraxial slope is :math:`x'=p_x/(1+\delta)`, so

.. math::

   \Delta x'=-\frac{K_{1L}}{1+\delta}x.

A lattice composed of thin quadrupoles and drifts can therefore have natural
chromaticity. The absence of an explicit momentum factor in the isolated kick
does not make the tune momentum-independent. Skew-quadrupole coupling must
likewise be assessed in the complete lattice map.

Twiss transport uses ``DQx`` and ``DQy`` for a prescribed momentum-dependent
phase advance. Adding quadrupole fields changes the combined optics. Recheck the
closed orbit, Twiss functions and momentum-dependent tune; zero length alone
does not establish that chromaticity is unchanged or existing optics are not double counted.

Tracking Model Comparison
-------------------------

The PASS quadrupole supports two thick lens body models, suitable for different precision and speed requirements.

Model Overview
~~~~~~~~~~~~~~

**drift-kick-drift-exact (DKD-exact)**: Splits the Hamiltonian into exact drift and thin lens kick, combined via symplectic splitting. Preserves the full :math:`p_z` nonlinear kinematics, but linear focusing and chromaticity have symplectic splitting errors (controllable by increasing the number of slices or using higher-order integrators).

**mat-kick-mat (MKM)**: Solves the analytical exact solution of the linearized equation of motion :math:`u'' + K_{\text{eff}} \chi/(1+\delta) \cdot u = 0`, constructing the transport matrix using trigonometric functions (focusing plane) and hyperbolic functions (defocusing plane). It solves the chosen paraxial equations analytically and accumulates their path-length increment; higher-order transverse terms of the full :math:`p_z` square root are not included.

Comparison Table
~~~~~~~~~~~~~~~~

.. list-table::
  :header-rows: 1
  :widths: 25 35 40

  * - Feature
    - drift-kick-drift-exact
    - mat-kick-mat
  * - Linear focusing
    - Splitting approximation of the selected second- or fourth-order integrator
    - Exact (analytical matrix)
  * - Linear chromaticity
    - Splitting approximation converging with the selected order
    - Analytical in the paraxial model, with explicit momentum dependence
  * - Nonlinear kinematics
    - Preserved (full :math:`p_z` square root)
    - Not included (linearized :math:`x' = p_x/(1+\delta)`)
  * - Longitudinal :math:`R_{56}`
    - Approximate
    - Exact (analytical formula)
  * - Path-length increment
    - From exact-drift kinematics
    - Includes the paraxial quadratic integral, not full higher-order kinematics
  * - Symplecticity
    - Strictly symplectic
    - Symplectic (matrix is symplectic)
  * - Computation speed
    - Depends on substep count and hardware
    - Depends on matrix operations, slicing and hardware

MKM Transport Matrix
~~~~~~~~~~~~~~~~~~~~~~~~~~

MKM solves the exact solution of the linearized equation. For a pure :math:`K_1` quadrupole, the u plane (focusing) uses sin/cos matrices, the v plane (defocusing) uses sinh/cosh matrices, with equivalent strength :math:`K = K_1 \chi / (1+\delta)` computed per particle.

For :math:`K_1 + K_{1s}` combined quadrupoles, **rotational diagonalization** is used:

.. math::

  \theta = \frac{1}{2}\operatorname{atan2}(-K_{1s},K_1), \quad K_{\text{eff}} = \sqrt{K_1^2 + K_{1s}^2}

After rotating to the principal axis frame, the matrix is applied, then rotated back. Key property: :math:`\theta` is independent of :math:`\delta` (:math:`K_1` and :math:`K_{1s}` scale proportionally by :math:`\chi/(1+\delta)`, so the ratio is unchanged), so the rotation is independent of particle momentum deviation.

Special cases:

.. list-table::
  :header-rows: 1
  :widths: 20 15 15 50

  * - Physical State
    - :math:`K_1`
    - :math:`K_{1s}`
    - :math:`\theta`
  * - Normal quadrupole
    - :math:`K_{\text{eff}}`
    - 0
    - 0 (no rotation)
  * - Pure skew quadrupole
    - 0
    - :math:`K_{\text{eff}}`
    - :math:`-\pi/4` (positive skew coefficient, with the coordinate transform above)
  * - Combined quadrupole
    - Nonzero
    - Nonzero
    - :math:`\frac{1}{2}\operatorname{atan2}(-K_{1s},K_1)`

For pure :math:`K_1+K_{1s}`, one matrix segment solves the chosen linear equations. Field errors or internal space charge add split interactions whose slicing and action nodes require convergence checks.

Each matrix segment requires :math:`1+\delta>0` and a finite, positive
:math:`p_s^2=(1+\delta)^2-p_x^2-p_y^2` at its entrance, midpoint and exit.
PASS marks particles that violate this condition as lost, with or without
spin tracking. These samples check the domain of the paraxial map.
The recorded loss position does not locate an exact physical crossing.

Spin in the MKM body
~~~~~~~~~~~~~~~~~~~~

With :doc:`../spin_tracking` enabled, each matrix segment supplies the entrance,
midpoint and exit momenta. For each half in order, the signed transverse field
integrals in units of the reference rigidity follow from the normalized
mechanical momentum change,

.. math::

   \frac{q}{P_0}\int (B_x,B_y)\,ds=(\Delta p_y,-\Delta p_x).

Each half uses the finite Thomas–BMT rotation for a fixed transverse field
direction with this integral. The orbit still uses the original full matrix.
This gives the spin angle along a planar matrix trajectory when the field
axis stays fixed. With motion in both planes, successive rotations about
changing axes generally do not commute. Check spin convergence by increasing
the number of slices even for a pure linear field. Field errors and edge
rotations remain separate.

MKM Limitations
~~~~~~~~~~~~~~~

MKM linearizes the kinematics: :math:`x' = p_x / (1+\delta)`, rather than the exact :math:`x' = p_x / p_z`. Expanding:

.. math::

  \frac{p_x}{p_z} = \frac{p_x}{1+\delta}\left(1 + \frac{p_x^2 + p_y^2}{2(1+\delta)^2} + \cdots\right)

MKM retains the paraxial transverse equations and their quadratic path-length
integral, not the higher-order transverse terms of the full square-root kinematics.
Its effective focusing still contains :math:`1/(1+\delta)`; higher-order
chromaticity is not generally zero. Large-amplitude studies require checks of
both model assumptions and numerical convergence. More integration slices cannot
restore terms omitted by the physical approximation.

Slice Count and Integrator Recommendations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
  :header-rows: 1
  :widths: 25 15 15 45

  * - Model
    - Recommended Slices
    - Recommended Integrator
    - Description
  * - mat-kick-mat
    - 1
    - — ¹
    - One segment for a pure linear field; check convergence after adding split interactions
  * - drift-kick-drift-exact
    - Needs testing ²
    - yoshida4
    - Slice count needs to be determined through convergence testing

¹ A pure MKM body uses its analytical matrix. Split interactions such as field errors require their own integration settings.

² DKD-exact slice count selection recommendations:

  - Slice count should be determined through **convergence testing**: compare tune and chromaticity under different slice counts to confirm convergence
  - For smooth fields, global splitting error is second order with uniform and fourth order with yoshida4; convergence of the chosen observables must be checked
  - The yoshida4 integrator has per-slice error :math:`O(\Delta s^5)` and global error :math:`O(\Delta s^4)`, under the smooth-field assumptions of the splitting method


Absolute normal/skew field errors and static DX/DY/DPSI alignment use the
common :ref:`en-error` interface. Alignment moves only the magnetic field;
apertures and SC boundaries remain in the design frame.

Application Scenarios
---------------------

- **Linear focusing**: Alternately arrange focusing (F) and defocusing (D) quadrupoles in a FODO structure to achieve transverse beam confinement
- **Chromaticity correction**: Utilize the natural chromaticity effect of quadrupoles, compensating chromaticity by adjusting sextupoles
- **Coupling correction**: Use skew quadrupoles (``k1sl``) to control :math:`x`-:math:`y` coupling and correct installation errors
- **Tune adjustment**: Change the working point (tune) by adjusting quadrupole strength, tuning the beam to the optimal working region
- **Dispersion matching**: Place quadrupoles after bending magnets to control the evolution of the dispersion function :math:`\eta(s)`
- **Beam transport lines**: Use quadrupoles in injection and extraction lines to focus the beam and control the beam envelope

References
----------

- Xsuite Physics Guide, Sec 1.10.3 (exact drift), Sec 1.10.5 (quadrupole)
- Xsuite source code: ``xtrack/beam_elements/elements_src/quadrupole.h``, ``track_magnet.h``, ``track_magnet_kick.h``, ``track_magnet_drift.h``
- Yoshida, H., "Construction of higher order symplectic integrators", Phys. Lett. A 150 (1990)
- MAD-X Physics Manual: quadrupole field and linear transport

Internal Space Charge
------------------------------------------

A positive-length element may set ``space_charge`` (JSON ``Space charge``)
to an ``ElementSpaceCharge`` object. ``Num slices`` controls external transport,
while ``Space charge.Num kicks`` controls SC integration. See :ref:`en-internal-space-charge`
for scheduling, shared resources, supported backends and examples.
