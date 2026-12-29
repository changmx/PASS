Particle spin tracking
======================

PASS can track a three-component polarization vector for each macroparticle
alongside its six-dimensional coordinates. This option follows the same
element and integration-slice sequence as the orbital tracking. Spin is passive:
it does not change the Lorentz-force orbit. It is disabled by default so that
existing inputs retain their original tracking behavior.

Configuration
-------------

Use ``PASS.para.schema.spin.SpinTrackingConfig`` in ``MainConfig.spin_tracking``,
or add the following top-level object to an existing JSON input:

.. code-block:: json

   "Spin tracking": {
       "Enabled": true,
       "Initial spin": [0.0, 1.0, 0.0],
       "Anomaly G": null,
       "Edge model": "hard-edge"
   }

.. list-table::
   :header-rows: 1
   :widths: 22 23 15 40

   * - Python field
     - JSON key
     - Default
     - Description
   * - ``enabled``
     - ``Enabled``
     - ``false``
     - Enable particle-level spin tracking.
   * - ``initial_spin``
     - ``Initial spin``
     - ``[0, 1, 0]``
     - Finite polarization vector in local (x, y, s) axes; its norm must not exceed one.
   * - ``anomaly_g``
     - ``Anomaly G``
     - ``null``
     - Magnetic anomaly G = (g - 2)/2; null selects the built-in value for a supported species and charge state.
   * - ``edge_model``
     - ``Edge model``
     - ``"hard-edge"``
     - Include implemented first-order spin fringe contributions; use ``"body-only"`` only for model comparisons.

The spin vector components are ``[Sx, Sy, Ss]`` in the right-handed local
reference frame: x is horizontal, y is vertical and s follows the design
trajectory. Every newly injected particle receives the configured vector; the
six-coordinate injection distribution is unchanged. Initial norms less than one
represent partial vector polarization.

Particle species and signed charge come from :doc:`injection`. Built-in magnetic
anomalies cover protons, antiprotons, deuterons, fully stripped helium-3, electrons
and positrons. Supply a finite, physically appropriate ``Anomaly G`` for other
charge states. For spin-1 particles only vector polarization is tracked; tensor
polarization is not included. Spin components use double precision even when
the six orbital coordinates use ``float32``.

The built-in bare nuclear anomalies follow
`NIST CODATA 2022 <https://physics.nist.gov/cuu/Constants/Table/allascii.txt>`_.
For magnetic moment :math:`\mu`, mass :math:`m`, charge :math:`Ze` and
spin quantum number :math:`I`, use
:math:`G=(\mu/\mu_N)(m/m_p)/(2ZI)-1`.

Physical model
--------------

For rest-frame polarization expressed in laboratory spatial axes, the
Thomas--BMT equation is

.. math::

   \frac{d\mathbf S}{dt}=\boldsymbol\Omega\times\mathbf S,\qquad
   \boldsymbol\Omega=-\frac{q}{m}\left[
   \left(G+\frac{1}{\gamma}\right)\mathbf B
   -\frac{G\gamma}{\gamma+1}(\boldsymbol\beta\cdot\mathbf B)\boldsymbol\beta
   -\left(G+\frac{1}{\gamma+1}\right)
        \boldsymbol\beta\times\frac{\mathbf E}{c}\right].

Here q is the signed particle charge, m its rest mass,
:math:`\boldsymbol\beta=\mathbf v/c` and :math:`\gamma` is the particle Lorentz
factor. The code uses the particle's energy and momentum at the corresponding
orbit substep and applies rotation maps to preserve the input spin norm,
up to floating-point error. In curved elements the rotation of the local
reference axes is handled separately from magnetic precession.

Representative models and limits:

* A pure on-axis reference orbit in a sector bend of signed angle
  :math:`\theta` gives a local spin rotation about y of :math:`-G\gamma\theta`
  with PASS's bend-angle convention. Normal/skew multipole kicks and the
  implemented hard-edge spin terms use the corresponding native orbit steps.
* The uniform-solenoid body uses an analytic spin map. For the ideal
  on-axis particle the rotation about s is :math:`-(1+G)k_s L`.
  See :doc:`element/solenoid` for fixed physical field and normalized-strength
  inputs and the supported fringe approximation.
* :doc:`element/exciter` uses the electric term for a transverse plate kick.
  :doc:`element/ac_dipole`, :doc:`element/kicker` and :doc:`element/bump` use
  magnetic fields. Each uses the signed impulse sampled by the orbital map.
  A thin pure dipole uses the analytic fixed-axis magnetic solution in the
  frame rotating with the momentum. Higher multipoles use the kick midpoint.
* The RF kick integrates the pure longitudinal electric-field spin term using
  the same physical momentum-energy change and arrival time as the native
  cavity map; it is not a three-dimensional cavity-field calculation.
* ``body-only`` omits the spin fringe contributions without changing the
  native orbital maps or the geometric reference-frame rotations. It is a
  controlled model comparison, not a modified physical magnet.

Example
-------

Save the following Python script as ``spin_example.py``. It generates a
self-contained 2 m lattice with a 400 MeV proton bunch, a bend, a quadrupole,
and a finite solenoid. No external optics or particle data are required.

.. code-block:: python

   from PASS.para.api import (
       MainConfig, Sequence, SpinMonitorItem, SpinTrackingConfig, generate_input,
   )
   from PASS.para.schema.bunch import BunchConfig, InjectionItem
   from PASS.para.schema.elements import QuadrupoleItem, SBendItem, SolenoidItem

   main = MainConfig(
       beam_name="proton", num_turns=1, circumference=2.0, backend="cpu",
       spin_tracking=SpinTrackingConfig(enabled=True, initial_spin=[0.0, 0.0, 1.0]),
   )
   main.timing.mode = "off"
   rows = [
       [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
       [0.001, 0.0003, 0.002, -0.0001, 0.0, 0.01],
       [-0.002, 0.001, 0.001, 0.004, 0.0, -0.01],
       [0.0, 0.0, 0.001, 0.0, 0.0, 0.0],
   ]
   bunch = BunchConfig(
       kinetic_energy=400e6, num_real_particles=4, num_macro_particles=4,
       insert_particle=rows,
   )
   sequence = Sequence()
   sequence.add("injection", InjectionItem(random_seed=33, bunches=[bunch]))
   sequence.add("B1", SBendItem(
       s=1.0, length=1.0, k0l=0.2, num_slices=8,
       model="rot-kick-rot", integrator="uniform",
   ))
   sequence.add("Q1", QuadrupoleItem(
       s=1.5, length=0.5, k1l=0.35, num_slices=8,
       model="mat-kick-mat", integrator="uniform",
   ))
   sequence.add("S1", SolenoidItem(s=2.0, length=0.5, bz=0.2, num_slices=4))
   sequence.add("spin_end", SpinMonitorItem(s=2.0, particle_ids=[1, 2, 3, 4]))
   generate_input(main, sequence, "spin_example.json")

.. code-block:: console

   python spin_example.py
   python -m PASS.validation spin_example.json
   pass-run spin_example.json --output spin_runs --task-name cpu_spin

For a supported NVIDIA GPU and compatible CuPy/CUDA installation, select the
GPU backend with the same input:

.. code-block:: console

   pass-run spin_example.json --backend=gpu --output spin_runs --task-name gpu_spin

The output of :doc:`monitor/spinmonitor` is in each run's ``particle/spin/``
directory. Compare both the mean polarization and the number of surviving
particles. For a spin-disabled control, remove all SpinMonitor commands and
omit the spin configuration or set its Enabled field to false.

Supported models and validation
-------------------------------

Use this feature for single-beam tracking through supported element maps.
The CPU implementation supports Injection, Drift, Marker, SBend, Quadrupole,
Sextupole, Octupole, Multipole, Solenoid, RFCavity, Exciter, ACDipole,
Kicker, Bump, the permitted bunch sorting
or slicing commands, and the supported monitor types. GPU spin tracking
supports Injection, Drift, Marker, SBend, Quadrupole, Sextupole, Octupole,
Multipole, pure aligned uniform-field Solenoid, RFCavity, Exciter, ACDipole,
Kicker, Bump and SpinMonitor.
For the GPU solenoid, multipole overlays, field/alignment errors and internal
space charge are not supported. A physical-field solenoid on GPU also requires
a pure aligned field even with spin disabled.

Unsupported command combinations, collective effects, internal space charge,
and the inactive upstream SBend ramping-file input are rejected; use
:doc:`input_validation` before tracking. Twiss-map transport has no implemented
spin model. Arbitrary three-dimensional field maps, tensor polarization,
spin backreaction and EDM are not provided. The hard-edge spin terms,
ideal RF kick and uniform-solenoid model do not substitute for measured
field maps or a hardware spin-control system.

The CPU and GPU calculations can be compared with the same injection
coordinates. Check orbital agreement with spin disabled, the on-axis
analytical bend/solenoid rotations, spin norms, and convergence under orbit
slice refinement. Use double-precision orbital coordinates for quantitative
many-turn spin studies and resolve relevant resonances with sufficient steps.
Compare accumulated phase as well as norm. A norm-preserving rotation can
still have a phase error. Place SpinMonitor at a tracked boundary. The orbit
map determines losses independently for each particle. A nonfinite spin on a
surviving particle raises an error at monitoring or run completion.
