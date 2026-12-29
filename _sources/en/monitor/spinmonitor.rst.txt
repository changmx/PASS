Spin monitor (SpinMonitor)
==========================

``SpinMonitor`` records the polarization of surviving particles in each bunch
and optionally the spin history of selected particle IDs. Enable particle
spin tracking as described in :doc:`../spin_tracking` before adding this
command.

Configuration
-------------

Place the monitor at injection (``S = 0``) or at the exit of a transport
element. At the same position the transport must execute before the monitor,
including when using explicit ``Order``. An entrance observation therefore
uses the exit of the preceding transport or the injection plane. To observe
at the end of an empty stretch, include the corresponding drift.
Internal integration slices do not execute external monitors. Preflight
rejects observations inside an unsplit element and at unreached positions.
The path from injection to the monitor must be continuous. Each transport
exit position must agree with the cumulative length within :math:`10^{-6}` m.
The monitor and its transport exit must share the same position key on the
:math:`10^{-10}` m ordering grid.

.. code-block:: python

   from PASS.para.schema.monitors import SpinMonitorItem
   from PASS.para.schema.sequence import Sequence

   sequence = Sequence()
   sequence.add("spin_end", SpinMonitorItem(
       s=2.0, sample_every_turns=1, particle_ids=[1, 2, 3, 4],
   ))

Equivalent JSON entry within the ``Sequence`` object:

.. code-block:: json

   "spin_end": {
       "S (m)": 2.0,
       "Command": "SpinMonitor",
       "Sample every (turns)": 1,
       "Particle IDs": [1, 2, 3, 4]
   }

.. list-table::
   :header-rows: 1
   :widths: 23 25 12 40

   * - Python field
     - JSON key
     - Default
     - Description
   * - ``s``
     - ``S (m)``
     - Required
     - Monitor position along the lattice.
   * - ``command``
     - ``Command``
     - ``SpinMonitor``
     - Command type.
   * - ``order``
     - ``Order``
     - ``null``
     - Optional ordering at the same s position.
   * - ``sample_every_turns``
     - ``Sample every (turns)``
     - 1
     - Positive integer; sample when the zero-based turn number is a multiple of this value.
   * - ``particle_ids``
     - ``Particle IDs``
     - ``[]``
     - Optional positive particle IDs (maximum 4096 entries). An empty list disables individual histories.

Preflight warns about duplicate IDs and IDs above the total macroparticle
count of the beam. A selected live particle is written once per sample.
An ID outside the allocated range produces no particle rows.
Rows follow the current order of particles within each bunch.
On GPU, the monitor computes bunch statistics and selects particle IDs
on the device. Only the summary and the selected live particle records
are copied to the host for output.

Output files
------------

Unlike the other statistical monitors, SpinMonitor produces CSV files in
``particle/spin/`` under the run directory. The name contains run time,
beam index, monitor name and s position. File suffixes distinguish
``*_spin_bunch.csv`` and, if particle IDs are requested,
``*_spin_particles.csv``. Each monitor file combines the sampled bunches;
``bunch_harmonic_id`` identifies the bunch. Data are flushed after each sample.

Bunch CSV columns:

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - Column name
     - Description
   * - ``turn``, ``s_m``, ``bunch_harmonic_id``
     - Zero-based turn, monitor position (m), bunch harmonic ID.
   * - ``live_macroparticles``, ``live_real_particles``
     - Surviving macroparticle count and sum of physical particle weights.
   * - ``Sx_mean``, ``Sy_mean``, ``Ss_mean``
     - Mean local spin vector of live particles.
   * - ``polarization``
     - Norm of the mean spin vector.
   * - ``spin_norm_mean``
     - Mean individual spin norm.
   * - ``spin_norm_max_error``
     - Maximum absolute deviation of individual spin norms from the initial norm.
   * - ``reference_gamma``, ``anomaly_G``
     - Reference Lorentz factor and particle magnetic anomaly.

Individual-particle CSV columns are ``turn``, ``s_m``,
``bunch_harmonic_id``, ``particle_id``, ``Sx``, ``Sy``, ``Ss``,
``gamma`` and ``arrival_time_s``. Only selected, live particle IDs are
recorded, with actual absolute arrival time in seconds.
Particles keep their identity across loss and regrouping.

For a populated bunch the mean vector is
:math:`\langle\mathbf S\rangle=(1/N_\mathrm{live})\sum_{i\in\mathrm{live}}\mathbf S_i`,
since PASS uses equal macroparticle weights within a bunch.
The polarization :math:`P=\lVert\langle\mathbf S\rangle\rVert` differs from
:math:`\langle\lVert\mathbf S_i\rVert\rangle` and from the signed vertical
component ``Sy_mean``. A bunch with no live particles has zero live count and
NaN spin statistics. Check transmission and particle IDs when interpreting a
change in polarization: loss of particles can bias the surviving-bunch mean.
