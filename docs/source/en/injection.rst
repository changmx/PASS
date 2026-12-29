Injection / Particle Generation
===============================

This module introduces the **Injection** command in PASS, which is used to generate specific particle distributions at the simulation starting position and inject the beam. The injection command supports independently setting transverse distribution, longitudinal distribution, beam parameters, offsets, etc. for each bunch, and is the entry point for particle simulation.

Injection supports single-turn and multi-turn operation. The incoming distribution,
injection schedule and transverse offsets determine how each batch enters the ring;
time-dependent Bump magnets can vary its subsequent transverse motion.

For an executable input-generation and tracking example, see :ref:`en-minimal-input-example`. Coordinate conventions are defined in :ref:`en-longitudinal-reference` below.

Interface parameters
----------------------------------------

Tables list public Python schema fields, JSON aliases and defaults. Set the sequence key to ``injection``; the runtime command name is supplied from that key. The bunch dictionaries are generated from ``InjectionItem.bunches``.

.. list-table::
   :header-rows: 1
   :widths: 18 25 13 14 30

   * - Python field
     - JSON key
     - Type
     - Default
     - Description / units
   * - ``s``
     - ``S (m)``
     - ``float``
     - ``0.0``
     - Injection position in m; must be zero.
   * - ``command``
     - ``Command``
     - ``str``
     - ``'Injection'``
     - Keep Injection.
   * - ``harmonic_number``
     - ``Harmonic Number``
     - ``int``
     - ``1``
     - Positive bunch-group count; equal to the number of bunch configurations.
   * - ``random_seed``
     - ``Random Seed``
     - ``int | None``
     - ``None``
     - Integer or None; None selects a nondeterministic seed. Reproducibility requires identical input and execution order.
   * - ``bunches``
     - ``bunch0, bunch1, ...``
     - ``list[BunchConfig]``
     - ``One default bunch``
     - One BunchConfig per group; declare empty groups with zero real and macro particles.

Bunch parameters
----------------

Each bunch uses ``bunch0`` , ``bunch1`` , ... as keys, and the value is a dictionary containing all parameters of that bunch. The parameters are described below in five groups: transverse, longitudinal, beam, distribution, and offset.

For ions with mass number :math:`A=Z+N>1`, the reference rest energy per nucleon
is :math:`m_0=M_{\mathrm{ion}}c^2/A`, obtained from the bundled mass catalog by
``ion_mass(A, Z, q)``. The catalog uses neutral-atom masses, subtracts the masses
of removed electrons, and adds their cumulative ionization energy. It does not
approximate every nucleon by one atomic mass unit. Electron/positron and
single-proton tracking retain their established constants.

This mass is shared by tracking, generated distributions, GUI energy/momentum
offset conversion, the automatic design clock and input validation. Kinetic
energy and momentum remain per nucleon. The stored charge-to-mass-number
magnitude is :math:`|q|/A`; RF applies the charge sign, giving the physical
energy-gain factor :math:`q/A`. Unsupported catalog species or charge states are reported as
errors. Changing the species mass changes reference velocity and magnetic
rigidity and the derived design clock. Explicitly supplied RF frequency tables
are physical waveform input and are not automatically recalibrated.

Transverse parameters
~~~~~~~~~~~~~~~~~~~~~

.. list-table::
  :header-rows: 1
  :widths: 17 24 10 8 12 29

  * - Python field
    - JSON key
    - Type
    - Unit
    - Default
    - Description
  * - ``alpha_x``
    - ``Alpha x``
    - float
    - -
    - ``0.0``
    - Horizontal Twiss parameter :math:`\alpha_x`
  * - ``alpha_y``
    - ``Alpha y``
    - float
    - -
    - ``0.0``
    - Vertical Twiss parameter :math:`\alpha_y`
  * - ``beta_x``
    - ``Beta x (m)``
    - float
    - m
    - ``1.0``
    - Horizontal Twiss parameter :math:`\beta_x`
  * - ``beta_y``
    - ``Beta y (m)``
    - float
    - m
    - ``1.0``
    - Vertical Twiss parameter :math:`\beta_y`
  * - ``emit_x``
    - ``RMS geometric emittance x (m'rad)``
    - float
    - m·rad
    - ``0.0``
    - Horizontal RMS geometric emittance :math:`\varepsilon_x`
  * - ``emit_y``
    - ``RMS geometric emittance y (m'rad)``
    - float
    - m·rad
    - ``0.0``
    - Vertical RMS geometric emittance :math:`\varepsilon_y`
  * - ``dx``
    - ``Dx (m)``
    - float
    - m
    - ``0.0``
    - Horizontal dispersion function :math:`D_x`
  * - ``dpx``
    - ``Dpx``
    - float
    - -
    - ``0.0``
    - Horizontal dispersion derivative :math:`D_{px}`
  * - ``dist_trans``
    - ``Transverse dist``
    - str
    - -
    - ``'gaussian'``
    - Transverse distribution type, options: ``gaussian`` , ``kv`` , ``waterbag`` , ``parabolic`` , ``uniform-real`` , ``uniform-phase``


Longitudinal parameters
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
  :header-rows: 1
  :widths: 17 24 10 8 12 29

  * - Python field
    - JSON key
    - Type
    - Unit
    - Default
    - Description
  * - ``sigma_z``
    - ``Sigma z (m)``
    - float
    - m
    - ``0.1``
    - Longitudinal RMS scale; full uniform interval width in coasting mode: :math:`\sigma_z`
  * - ``dp``
    - ``Sigma dp/p``
    - float
    - -
    - ``0.001``
    - Momentum spread RMS value :math:`\sigma_{\delta}`
  * - ``dist_longi``
    - ``Longitudinal dist``
    - str
    - -
    - ``'gaussian'``
    - Longitudinal distribution type, options: ``gaussian`` , ``coasting`` , ``matchz`` , ``matchdp``
  * - ``rf_voltage``
    - ``RF Voltage (V)``
    - float
    - V
    - ``0.0``
    - Signed physical RF voltage (required for ``matchz`` and ``matchdp`` distributions)
  * - ``rf_phase``
    - ``RF Phase (rad)``
    - float
    - rad
    - ``0.0``
    - Physical waveform phase :math:`\phi_s` at the matching reference event; see :ref:`en-injection-matching-phase`
  * - ``harmonic_id``
    - ``Harmonic ID of this bunch``
    - int
    - -
    - ``0``
    - Bunch-group index :math:`h_{\mathrm{id}}`, defining the nominal grouping slot :math:`z_{\mathrm{center}}=h_{\mathrm{id}}C/h_{\mathrm{group}}`
  * - ``rf_s_position``
    - ``RF S Position Refer to Injection Point (m)``
    - float
    - m
    - ``0.0``
    - Longitudinal position of the RF cavity relative to the injection point, used to back-propagate the distribution generated at s\_rf to the injection point s=0
  * - ``momentum_offset_dp``
    - ``Momentum Offset dp``
    - float
    - -
    - ``0.0``
    - Bunch-level average momentum deviation :math:`\delta_0` , added to each particle's dp. Mutually exclusive with ``kinetic_energy_offset``
  * - ``kinetic_energy_offset``
    - ``Kinetic Energy Offset (eV)``
    - float
    - eV
    - ``0.0``
    - Bunch-level kinetic energy offset, internally converted to ``momentum_offset_dp`` . Mutually exclusive with ``momentum_offset_dp``


Beam parameters
~~~~~~~~~~~~~~~

.. list-table::
  :header-rows: 1
  :widths: 17 24 10 8 12 29

  * - Python field
    - JSON key
    - Type
    - Unit
    - Default
    - Description
  * - ``kinetic_energy``
    - ``Kinetic Energy per Nucleon (eV/u)``
    - float
    - eV/u
    - ``Required``
    - Kinetic energy per nucleon
  * - ``num_real_particles``
    - ``Number of Real Particles``
    - int
    - -
    - ``Required``
    - Planned total number of real particles over all injection events for this bunch
  * - ``num_macro_particles``
    - ``Number of Macro Particles``
    - int
    - -
    - ``Required``
    - Planned total number of macro particles over all injection events for this bunch
  * - ``injection_turns``
    - ``Total Injection Turns``
    - int
    - -
    - ``1``
    - Exclusive stop turn, counted from turn 0; positive integer, default 1
  * - ``injection_interval``
    - ``Injection Interval``
    - int
    - -
    - ``1``
    - Injection interval in turns; positive integer, default 1


Distribution parameters
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
  :header-rows: 1
  :widths: 17 24 10 8 12 29

  * - Python field
    - JSON key
    - Type
    - Unit
    - Default
    - Description
  * - ``is_load_from_file``
    - ``Is Load Distribution from File``
    - bool
    - —
    - ``False``
    - Whether to load particle distribution from file
  * - ``file_path``
    - ``Distribution File Path``
    - str
    - —
    - ``''``
    - Distribution file path (``.h5``, ``.hdf5`` or ``.tfs`` table)
  * - ``file_mode``
    - ``Distribution File Mode``
    - str
    - —
    - ``'sequential'``
    - ``sequential`` (default) reads successive rows for each bunch; ``repeat`` reads from the beginning at each injection event
  * - ``save_init_dist``
    - ``Is Save Initial Distribution``
    - bool
    - —
    - ``False``
    - Whether to save the initial distribution
  * - ``insert_particle``
    - ``Insert Particle Coordinate``
    - list
    - —
    - ``[]``
    - Replace the first rows of the first batch after offsets are applied, using ``[[x, px, y, py, z, dp], ...]``; these rows are included in the planned particle count
  * - ``insert_particle_file``
    - ``Insert Particle File``
    - str or null
    - —
    - ``null``
    - TFS/HDF5 table with ``x, px, y, py, z, dp`` columns, replacing first-batch rows after offsets
  * - ``scan_grid``
    - ``Scan Grid``
    - object or null
    - —
    - ``null``
    - Cartesian x/y grid for every initial dp value; replaces first-batch rows after offsets


Offset parameters
~~~~~~~~~~~~~~~~~

The horizontal offset ( ``Offset x`` ) and vertical offset ( ``Offset y`` ) have the same structure, each containing the following sub-parameters:

.. list-table::
  :header-rows: 1
  :widths: 17 24 10 8 12 29

  * - Python field
    - JSON key
    - Type
    - Unit
    - Default
    - Description
  * - ``is_offset``
    - ``Is Offset``
    - bool
    - —
    - ``False``
    - Whether to enable offset
  * - ``is_load_from_file``
    - ``Is Load From File``
    - bool
    - —
    - ``False``
    - Whether to load offset data from file
  * - ``file_path``
    - ``File Path``
    - str
    - —
    - ``''``
    - Offset data file path ( ``.tfs`` format)
  * - ``file_time_kind``
    - ``File Time Kind``
    - str
    - —
    - ``'turn'``
    - Legacy compatibility field; preserved on save. The offset table's
      ``turn`` or ``time (s)`` column determines its time axis. This value
      does not override the column; the GUI displays automatic detection.
  * - ``offset_position``
    - ``Offset Position (m)``
    - float
    - —
    - ``0.0``
    - Position offset
  * - ``offset_momentum``
    - ``Offset Momentum (rad)``
    - float
    - —
    - ``0.0``
    - Momentum offset


Additional bunch options
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 18 25 13 14 30

   * - Python field
     - JSON key
     - Type
     - Default
     - Description / units
   * - ``reference_arrival_time``
     - ``Reference arrival time (s)``
     - ``float | None``
     - ``None``
     - Initial source reference passage time in seconds; None uses the automatic design clock.
   * - ``output_format``
     - ``Output format``
     - ``str``
     - ``'hdf5'``
     - Initial-distribution table format: hdf5-gzip1, hdf5 or tfs.
   * - ``offset_x``
     - ``Offset x``
     - ``OffsetConfig``
     - ``OffsetConfig()``
     - Horizontal OffsetConfig; see the offset table above.
   * - ``offset_y``
     - ``Offset y``
     - ``OffsetConfig``
     - ``OffsetConfig()``
     - Vertical OffsetConfig; see the offset table above.

Defaults are configuration defaults, not guaranteed complete physical inputs. In particular, explicitly supply positive emittances for Gaussian generation. ``harmonic_number`` belongs to InjectionItem and is also used by matched-distribution initialization; it is not a BunchConfig field.

Input file
----------

.. code-block:: json

  {
      "Beam Name": "proton",
      "Number of Protons": 1,
      "Number of Neutrons": 0,
      "Number of Charges": 1,
      "Transition Gamma": 4.8,
      "Number of turns": 5,
      "Circumference (m)": 251.327,
      "Backend (gpu/cpu)":"cpu",
      "Number of GPU devices": 1,
      "Device Id": [
          0
      ],
      "Output directory": "./output",
      "Is plot figure": true,
      "Sequence": {
          "injection": {
              "S (m)": 0.0,
              "Command": "Injection",
              "Harmonic Number": 1,
              "bunch0": {
                  "Kinetic Energy per Nucleon (eV/u)": 45e6,
                  "Number of Real Particles": 100000000000,
                  "Number of Macro Particles": 100000,
                  "Is Load Distribution from File": false,
                  "Distribution File Path": "",
                  "Total Injection Turns": 1,
                  "Injection Interval": 1,
                  "Alpha x": -2.614303952,
                  "Alpha y": 1.57442348,
                  "Beta x (m)": 0.5,
                  "Beta y (m)": 0.5,
                  "RMS geometric emittance x (m'rad)": 0.00019999999999999998,
                  "RMS geometric emittance y (m'rad)": 9.999999999999999e-05,
                  "Dx (m)": 0.0,
                  "Dpx": 0.0,
                  "Sigma z (m)": 30,
                  "Sigma dp/p": 0.005,
                  "Transverse dist": "gaussian",
                  "Longitudinal dist": "matchz",
                  "RF Voltage (V)": 100e3,
                  "RF Phase (rad)": 0.5235987755982988,
                  "Harmonic ID of this bunch": 0,
                  "RF S Position Refer to Injection Point (m)": 0.0,
                  "Offset x": {
                      "Is Offset": false,
                      "Is Load From File": false,
                      "File Path": "",
                      "File Time Kind": "turn",
                      "Offset Position (m)": 0.0,
                      "Offset Momentum (rad)": 0.0
                  },
                  "Offset y": {
                      "Is Offset": false,
                      "Is Load From File": false,
                      "File Path": "",
                      "File Time Kind": "turn",
                      "Offset Position (m)": 0.0,
                      "Offset Momentum (rad)": 0.0
                  },
                  "Is Save Initial Distribution": true,
                  "Insert Particle Coordinate": [[0,0,0,0,0,0]]
              }
          },
          "StatMonitor1":{
              "S (m)": 0.0,
              "Command": "StatMonitor"
          }
      }
  }


.. _en-longitudinal-reference:

Longitudinal coordinate and reference time
------------------------------------------------

At a specified lattice location, ``bunch.t0`` is the actual passage time
:math:`T_b` of the ideal reference particle of bunch b. The stored, continuous
coordinate is a time difference expressed in metres:

.. math::

   z_i=\beta_b c(T_b-t_i),\qquad t_i=T_b-\frac{z_i}{\beta_b c}.

Positive z means earlier arrival. The reference particle is neither an
automatically recentered bunch centroid nor necessarily a stable RF synchronous
particle. No particle or bunch arrival-correction state is stored. All six
particle coordinates retain the configured storage precision. PASS sums the
float64 flight times of successive elements exactly and rounds ``bunch.t0``
to float64 seconds when read. This prevents accumulated addition errors from
moving a reference passage across a waveform boundary. The time windows retain
their stated endpoints. Local phase reduction never overwrites ``p.z``.

Reference transformations
~~~~~~~~~~~~~~~~~~~~~~~~~

A pure reference change at the same physical location preserves time and
mechanical momentum:

.. math::

   z_i'=\frac{\beta_b'}{\beta_b}z_i+\beta_b'c(T_b'-T_b),\qquad
   p_{x,y}'=p_{x,y}\frac{P_{0,b}}{P_{0,b}'},\qquad
   \delta_i'=\frac{P_{0,b}(1+\delta_i)}{P_{0,b}'}-1.

Injection and regrouping apply the required coordinate conversions locally;
``PASS/core/bunch.py`` updates the reference energy parameters. For a zero-length
RF energy kick, :math:`T_b'=T_b`, so z scales by the reference velocity ratio.
The particle energy also receives the physical RF kick; this is distinct from
the pure normalization transformation. See :doc:`element/rfcavity`.

Transport advances the reference event by its reference flight time. In an
exact straight drift of length L, :math:`\Delta T_b=L/(\beta_b c)` and
:math:`\Delta t_i=LE_i/(cP_{s,i})`. Other transfer maps retain their documented
approximations. Quadrupole strengths remain normalized by the reference
momentum; see the relevant element pages for their transport maps.

Fixed macro-particle weights
----------------------------

All populated bunches within one beam must use the same represented real-particle
count per macro particle, given by ``Number of Real Particles / Number of Macro
Particles`` in the initial input. Different input weights are rejected. This
fixed value applies to every planned injection batch. Injection
activates reserved particles; it does not rescale their weights according to
the current population, losses, or destination bunch.

Sorting and regrouping retain this scalar weight, including in empty groups.
No per-particle weight or wake-charge array is allocated. Rounded diagnostic
real-particle counts never feed back into the weight. Slicer, SpaceCharge and
WakeField use the same fixed ``bunch.ratio``; only particles with ``tag > 0``
contribute. Injection and losses change the active population, never the
weight of the remaining particles.

Reference-momentum precision
----------------------------

The incoming momentum deviation is converted to the circulating reference as

.. math::

  \delta_{\mathrm{circ}} =
  \frac{p_{0,\mathrm{inj}}}{p_{0,\mathrm{circ}}}\delta_{\mathrm{inj}}
  + \frac{p_{0,\mathrm{inj}}-p_{0,\mathrm{circ}}}{p_{0,\mathrm{circ}}}.

This form avoids subtracting nearly equal unit-sized values. The shared CPU/GPU
injection path evaluates the conversion in FP64 before storing the result in the
configured particle precision. Equal reference momenta preserve the incoming
``dp`` values exactly, including small FP32 deviations. All six particle arrays
retain their common configured FP32 or FP64 dtype.


.. _en-multiturn-injection:

Multi-turn injection and transverse painting
--------------------------------------------

Injection schedule and particle population
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each bunch has its own injection schedule. Let ``Total Injection Turns`` be
:math:`T` and ``Injection Interval`` be :math:`\Delta n`. Injection occurs at

.. math::

   n_k=k\Delta n<T,\qquad
   k=0,\ldots,N_{\mathrm{event}}-1,\qquad
   N_{\mathrm{event}}=\left\lceil\frac{T}{\Delta n}\right\rceil.

The stop turn is excluded. ``Number of Macro Particles`` gives the planned
total :math:`N` for the bunch. Each event receives
:math:`\lfloor N/N_{\mathrm{event}}\rfloor` particles; the first event also
receives the remainder. Events assigned zero particles add no population.
The simulation must run through every event assigned particles to inject the
full population. For a nonempty source with ``Is Save Initial Distribution``
enabled, the distribution is saved at the last scheduled event, even when that
event adds zero particles. After all particles are injected and all requested
saves have succeeded, subsequent Injection calls return immediately without
searching the event schedules or recording additional turn numbers.

Reserved particles have ``tag=0`` and contribute neither tracking nor charge
deposition, statistics or losses. Injection activates only the current batch.
Live particles have ``tag>0``; lost particles have ``tag<0`` and retain their
loss coordinates. The identity ``abs(tag)`` of an injected particle remains
unchanged by sorting or loss. The fixed macro-particle weight defined above
applies throughout injection and storage.

An injection batch identifies when particles enter the ring. Longitudinal bunch
groups are specified separately by ``Harmonic Number`` and
``Harmonic ID of this bunch``. Completing injection ends particle loading;
circulating particles continue to follow the lattice and any active waveforms.

Incoming distribution and offsets
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With ``Is Load Distribution from File=true``, each bunch reads its own HDF5 or TFS table
with columns ``x``, ``px``, ``y``, ``py``, ``z`` and ``dp``. Positions are in metres;
momenta use the specified injection reference momentum. ``Distribution File Mode``
controls row selection:

* ``sequential`` consumes consecutive rows across events. The file must contain
  at least the planned total number of particles for that bunch.
* ``repeat`` starts at row zero at each event, taking that event's particle count.
  The file must contain at least the largest batch. Reusing source coordinates
  still creates new particles with distinct identities.

Otherwise, Injection generates the selected transverse and longitudinal
distributions for each batch. Generated and loaded particles both receive the
configured horizontal dispersion and ``Offset x`` / ``Offset y``. The offsets
apply only at injection. A file-based offset is linearly interpolated at the
injection turn or physical incoming reference passage time, according to its
``turn`` or ``time (s)`` column. The latter includes the offset from an explicit
``Reference arrival time (s)``. Turn nodes must be nonnegative integers; time
nodes in seconds may be negative. Nodes must increase strictly and all values
must be finite. The position and momentum columns are ``x (m)`` / ``px (rad)``
or ``y (m)`` / ``py (rad)``. Preflight checks that each enabled table covers the
events at which particles are actually injected during this run. Queries outside
the table domain raise an error; endpoint values are not held beyond that domain.

``Insert Particle Coordinate``, ``Insert Particle File`` and ``Scan Grid`` are
mutually exclusive ways to replace the first rows of the first batch after these
offsets, before conversion to the circulating reference. The batch must contain
enough rows for these explicitly specified particles; they replace reserved rows
and do not increase the planned count or change macro-particle weights. The file
option accepts the same six lowercase coordinate columns as a distribution file,
but does not apply momentum, dispersion or transverse offsets to its rows. It
reads all rows once, only for the first batch; input tags are not imported.
Missing input rows, non-finite coordinates, or nonpositive longitudinal momentum
cause an error before the affected batch is activated. If a grid or explicit file
fills the entire first batch and distribution-file loading is disabled, the
unused random generation is skipped. Partial replacements leave the other rows
generated and offset as usual.

If manual coordinates supply the entire distribution in one active batch,
unused random generation is also skipped and positive Gaussian emittances are
not required. A manual replacement of only the first batch in a multi-batch
source retains the existing random-number sequence for later generated batches.
Skipping a complete manual bunch no longer consumes discarded random draws.
Later randomly generated bunches in the same Injection command can therefore
have different fixed-seed coordinates than older versions. Repeated runs with
the same seed and configuration in the current version remain deterministic.
Skipping a complete manual bunch no longer consumes discarded random draws.
Later randomly generated bunches in the same Injection command can therefore
have different fixed-seed coordinates than older versions. Repeated runs with
the same seed and configuration in the current version remain deterministic.

The incoming physical momentum remains determined by the specified injection
energy even when the circulating beam has accelerated. Injection converts the
incoming momenta and longitudinal coordinate to the destination bunch reference
while preserving physical momentum and arrival time, as defined in
:ref:`en-longitudinal-reference`.

Cartesian scan coordinates
~~~~~~~~~~~~~~~~~~~~~~~~~~

``Scan Grid`` generates the full Cartesian product of the x and y axes and the
``dp values`` list in one bunch. Every dp value receives the entire x/y grid.
The x index changes fastest, followed by y and then dp. This is initial-coordinate
generation only: the user still chooses every tracking command and effect.

.. code-block:: json

   "Scan Grid": {
       "X range (m)": [-0.01, 0.01],
       "Y range (m)": [-0.008, 0.008],
       "Number of x points": 21,
       "Number of y points": 17,
       "dp values": [-0.01, 0.0, 0.01],
       "px": 0.0,
       "py": 0.0,
       "z (m)": 0.0
   }

This grid contains 1071 particles, so the first injection batch must have at least
1071 reserved particles. Ranges include both endpoints. A one-point axis requires
identical endpoints; a multi-point axis requires increasing endpoints. Point
counts are positive integers, dp values are finite and distinct, and every point
must satisfy :math:`1+\delta>\sqrt{p_x^2+p_y^2}`. The fixed ``px``, ``py`` and
``z (m)`` fields default to zero. Here ``px`` and ``py`` mean mechanical momenta
divided by the incoming reference momentum, not geometric slopes.

Python callers can construct ``ScanGridConfig`` or use
``PASS.utils.scan_grid.generate_scan_grid(x_values, y_values, dp_values)``.
The latter returns ``coordinates`` with columns ``[x, px, y, py, z, dp]``,
``indices`` with columns ``[dp_index, y_index, x_index]``, and the three axes.
It also accepts fixed ``px``, ``py`` and ``z`` keyword arguments.

The supplied coordinates are exact in the incoming reference. Converting to a
different circulating momentum or clock can change their stored ``dp`` and
``z`` while preserving physical momentum and arrival time. Analyse actual
post-injection initial coordinates and group scans by initial dp, since RF can
subsequently change dp. All scan particles retain the normal beam weight and
participate in the configured collective effects.

Transverse painting with Bump magnets
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Painting fills transverse phase space over successive injection events by
varying the incoming beam position and momentum, the circulating orbit, or both.
``Offset x`` and ``Offset y`` prescribe the incoming beam coordinates at the
injection point. :doc:`element/bump` supplies horizontal and vertical pulsed
magnetic kicks along the circulating lattice. Every live particle passing a
Bump receives its kick, including particles from earlier batches.

Incoming coordinates and Bump transport use the same fixed machine coordinates.
Specify the incoming centroid at the injection plane and the physical magnet
waveforms separately; an orbit displacement is not itself a magnet kick.
In particle-time mode, the waveform is sampled at
:math:`t_i=t_0-z_i/(\beta_0c)` plus the configured ``Time offset (s)``. The table
must cover the arrival times of the particles being deflected. The Bump page
defines reference-time sampling, interpolation and pulse-boundary behavior.

Injection creates or loads particles at the injection plane and applies the
specified offsets. Lattice elements perform subsequent transport and loss
checks. In particular, :doc:`element/elseparator` evaluates electric deflection
and electrode or vacuum-wall contact when particles pass through that element.
Particles specified at the ES exit begin tracking at that plane; Injection
does not apply an additional geometric acceptance cut.

Observing injection
~~~~~~~~~~~~~~~~~~~

Place :doc:`monitor/distmonitor` at the desired observation plane and turn to
save the injected population. At :math:`s=0`, Injection executes before the
monitor, so the snapshot includes the current batch. Enable
``Include injection metadata`` to save ``particle_id``, ``injection_turn`` and
``injection_batch``. Turn and batch indices start at zero; each source bunch
has its own batch index, so use ``particle_id`` for particle matching.

All three output formats (``tfs``, ``hdf5`` and ``hdf5-gzip1``) exclude pending slots,
retain lost particles and report ``NumPending``. Select ``tag>0`` when examining
the live phase-space distribution at the monitor. Coordinates of lost particles
refer to their loss locations. Use :doc:`monitor/statmonitor` for the evolution
of the circulating population and its statistical moments.


Introduction to particle distribution types
-------------------------------------------

In the PASS program, the initial particle distribution is implemented by the **Injection** command. In the **Injection** command, different distribution information can be set independently for each bunch.

Transverse particle distribution
--------------------------------

Currently, the PASS program supports generating the following transverse particle distributions: **horizontally-vertically decoupled 2D Gaussian distribution** , **4D KV distribution** , **4D waterbag distribution** , **4D parabolic distribution** , **uniform-real** , and **uniform-phase**.

The input emittances :math:`\varepsilon_x,\varepsilon_y` are RMS geometric emittances in m rad. The names ``uniform-real`` and ``uniform-phase`` describe the defining transverse projections: a uniform spatial rectangle and independently uniform phase-space ellipses, respectively. Here "phase" means transverse phase space. The distributions below describe the intrinsic transverse coordinates before dispersion and injection offsets are added.

The KV, waterbag and parabolic distributions define a generalized hyper-ellipsoid boundary in the 4D phase space :math:`(x, p_x, y, p_y)`. To simplify the derivation, first take zero Twiss alpha and introduce **normalized coordinates** :

.. math::

  X = \frac{x}{a}, \quad P_x = \frac{p_x}{b}, \quad Y = \frac{y}{c}, \quad P_y = \frac{p_y}{d}

where :math:`a, b, c, d` are the **maximum physical envelope boundaries (hard boundaries)** of the beam in the corresponding dimensions. Under this normalized coordinate system, the 4D hyper-ellipsoid boundary simplifies to a unit hypersphere:

.. math::

  r^2 = X^2 + P_x^2 + Y^2 + P_y^2 \le 1

For nonzero Twiss alpha, the corresponding normalized momentum includes the shear :math:`\alpha_x x+\beta_xp_x` (and similarly in y); rescaling the physical momentum alone does not remove the phase-space tilt.

The following describes each transverse particle distribution in detail. For 4D distributions, their projections onto the 1D plane have a unified power-law form. Let the distribution density in 4D phase space be :math:`f(r^2) \propto (1-r^2)^{\alpha}` (`\alpha \ge 0`, defined within the 4D unit ball :math:`B^4`), then the 1D marginal distribution for any single normalized coordinate :math:`u` is:

.. math::

  \rho(u) \propto (1-u^2)^{\frac{n-1}{2}+\alpha}, \quad |u| \le 1

where :math:`n=4` is the phase space dimension. For distributions uniformly distributed on the :math:`n`-dimensional sphere :math:`S^{n-1}` (such as KV), the 1D projection is:

.. math::

  \rho(u) \propto (1-u^2)^{\frac{n-3}{2}}

The 1D projections of each distribution are summarized below:

.. list-table::
  :header-rows: 1
  :widths: 25 20 15 15 25

  * - Distribution
    - 4D density
    - :math:`\alpha`
    - 1D projection power
    - 1D projection form
  * - uniform-real (2D squares)
    - —
    - —
    - 0
    - :math:`\rho(u) = \mathrm{const}`
  * - uniform-phase (2D disks)
    - Constant on :math:`B^2\times B^2`
    - —
    - :math:`\frac{1}{2}`
    - :math:`\rho(u) \propto \sqrt{1-u^2}`
  * - KV ( :math:`S^3` sphere)
    - :math:`\delta(r-1)`
    - —
    - :math:`\frac{1}{2}`
    - :math:`\rho(u) \propto \sqrt{1-u^2}`
  * - Waterbag ( :math:`B^4` uniform)
    - :math:`1`
    - 0
    - :math:`\frac{3}{2}`
    - :math:`\rho(u) \propto (1-u^2)^{3/2}`
  * - Parabolic ( :math:`B^4` , :math:`1-r^2` )
    - :math:`(1-r^2)^1`
    - 1
    - :math:`\frac{5}{2}`
    - :math:`\rho(u) \propto (1-u^2)^{5/2}`

The following describes each transverse particle distribution in detail:

  - **Independent 2D Gaussian distribution (Gaussian)**

    In the :math:`x-p_x` and :math:`y-p_y` phase spaces, transverse coordinates following a Gaussian distribution are generated independently. The particle distribution in transverse phase space uses a :math:`4\sigma` truncation, i.e., only particles satisfying:

    .. math::

       |x| \le 4\sigma_x, \quad |y| \le 4\sigma_y

    are retained.

    For the 2D phase space Gaussian distribution ( :math:`x-p_x` and :math:`y-p_y` ), the particle inclusion ratios corresponding to different RMS emittances are as follows:

    +------------------------------------------+------------------------+-----------------+
    | :math:`\epsilon/\epsilon_{\mathrm{rms}}` | Truncation range       | Retained ratio  |
    +==========================================+========================+=================+
    | 1                                        | :math:`1\sigma`        | 39.346934029%   |
    +------------------------------------------+------------------------+-----------------+
    | 2                                        | :math:`\sqrt{2}\sigma` | 63.212055883%   |
    +------------------------------------------+------------------------+-----------------+
    | 4                                        | :math:`2\sigma`        | 86.466471676%   |
    +------------------------------------------+------------------------+-----------------+
    | 6                                        | :math:`\sqrt{6}\sigma` | 95.021293163%   |
    +------------------------------------------+------------------------+-----------------+
    | 9                                        | :math:`3\sigma`        | 98.889100346%   |
    +------------------------------------------+------------------------+-----------------+
    | 16                                       | :math:`4\sigma`        | 99.966453737%   |
    +------------------------------------------+------------------------+-----------------+

    This table describes an elliptical cut on the phase-space invariant. The implemented independent position cuts in x and y have a different retained fraction; do not use the table as their acceptance probability.

    The specific truncation ratio can be calculated using the following function:

    .. code-block:: python

        import numpy as np

        def fraction_by_emittance(epsilon, epsilon_rms):
            fraction = 1 - np.exp(-epsilon / (2 * epsilon_rms))
            print(f"eps/eps_rms = {epsilon/epsilon_rms}, particle proportion = {fraction:.9%}")

        for epsi in (1, 2, 4, 6, 8, 9, 16, 25, 36):
            fraction_by_emittance(epsilon=epsi, epsilon_rms=1)

  - **4D KV (Kapchinskij-Vladimirskij) distribution**

    In the :math:`x-p_x-y-p_y` four-dimensional phase space, a particle distribution **uniformly distributed on the surface of a four-dimensional hyper-ellipsoid** is generated, which is an idealized distribution existing only on the 4D spherical shell. Under this distribution, the space charge field produced by the particles is strictly linear within the bunch, in the ideal continuous free-space transverse model. Finite sampling and conducting boundaries modify this result.

    After integrating out two dimensions, the projection of the KV distribution onto any 2D plane (such as the :math:`x-p_x` plane) is a uniformly filled ellipse. After further integrating out one dimension, the projection of the KV distribution onto the 1D plane is a semi-ellipse (or semi-circle) distribution. The detailed derivation is as follows: the KV distribution is uniformly distributed on the 4D hypersphere :math:`S^3` ( :math:`r^2 = 1` ). To obtain the 1D marginal distribution of :math:`u_x`, the remaining three coordinates on :math:`S^3` need to be integrated:

    .. math::

       \rho(u_x) \propto (1-u_x^2)^{\frac{n-3}{2}} = (1-u_x^2)^{\frac{1}{2}}

    i.e., the 1D projection power is :math:`\frac{1}{2}` .

    .. note::

      According to the integration: in the :math:`x-p_x` and :math:`y-p_y` phase planes, the full emittance of the KV distribution is 4 times the RMS emittance.

    i.e., all particles in the KV distribution are within the :math:`2\sigma` truncation range. However, the program still retains particles satisfying:

    .. math::

       |x| \le 4\sigma_x, \quad |y| \le 4\sigma_y


  - **4D Waterbag distribution**

    In the :math:`x-p_x-y-p_y` four-dimensional phase space, a particle distribution **uniformly distributed inside the four-dimensional hyper-ellipsoid** is generated.

    After integrating out two dimensions, the projection of the waterbag distribution onto any 2D plane (such as the :math:`x-p_x` plane) follows a parabolic distribution. After further integrating out one dimension, the projection of the waterbag distribution onto the 1D plane is a :math:`\frac{3}{2}` -power parabolic distribution. The detailed derivation is as follows: the waterbag distribution is uniformly distributed inside the 4D hyper-ball :math:`B^4` ( :math:`f(r^2) = 1` , i.e., :math:`\alpha = 0` ). To obtain the 1D marginal distribution of :math:`u_x`, the remaining three coordinates on :math:`B^4` need to be integrated, and the remaining part is a 3D ball of radius :math:`\sqrt{1-u_x^2}` :

    .. math::

       \rho(u_x) \propto V_3\!\left(\sqrt{1-u_x^2}\right) \propto (1-u_x^2)^{\frac{3}{2}}

    where :math:`V_3(R) \propto R^3` is the 3D ball volume. i.e., the 1D projection power is :math:`\frac{3}{2}` .

    .. note::

      According to the integration: in the :math:`x-p_x` and :math:`y-p_y` phase planes, the full emittance of the waterbag distribution is 6 times the RMS emittance.

    i.e., all particles in the waterbag distribution are within the :math:`\sqrt{6}\sigma` truncation range. However, the program still retains particles satisfying:

    .. math::

       |x| \le 4\sigma_x, \quad |y| \le 4\sigma_y


  - **4D Parabolic distribution**

    In the :math:`x-p_x-y-p_y` four-dimensional phase space, a particle distribution with **density decreasing parabolically from the center outward as r increases** is generated. It represents a centrally concentrated distribution within a finite phase-space boundary.

    After integrating out two dimensions, the projection of the parabolic distribution onto any 2D plane (such as the :math:`x-p_x` plane) follows a quadratic parabolic distribution. After further integrating out one dimension, the projection of the parabolic distribution onto the 1D plane is a :math:`\frac{5}{2}` -power parabolic distribution. The detailed derivation is as follows: the 4D density of the parabolic distribution is :math:`f(r^2) \propto (1-r^2)^1` ( :math:`\alpha = 1` ). To obtain the 1D marginal distribution of :math:`u_x`:

    .. math::

       \rho(u_x) \propto (1-u_x^2)^{\frac{n-1}{2}+\alpha} = (1-u_x^2)^{\frac{3}{2}+1} = (1-u_x^2)^{\frac{5}{2}}

    i.e., the 1D projection power is :math:`\frac{5}{2}` .

    .. note::

      According to the integration: in the :math:`x-p_x` and :math:`y-p_y` phase planes, the full emittance of the parabolic distribution is 8 times the RMS emittance.

    i.e., all particles in the parabolic distribution are within the :math:`\sqrt{8}\sigma` truncation range. However, the program still retains particles satisfying:

    .. math::

       |x| \le 4\sigma_x, \quad |y| \le 4\sigma_y


  - **uniform-real distribution**

    In the :math:`x-p_x` and :math:`y-p_y` phase spaces, 2D uniform square distributions are generated independently. For each transverse plane, uniform sampling is performed within the square region :math:`[-1, 1] \times [-1, 1]` in normalized coordinates :math:`(u, v)` , and then mapped to physical coordinates through Twiss parameters. The ideal continuous distribution has RMS emittance equal to the input parameter :math:`\varepsilon` , the squared coordinate half-width is 3 times its variance, and the position projection lies within the :math:`\sqrt{3}\sigma` truncation range. This distribution can simulate the initial beam produced by an electron gun, etc.

    After integrating out one dimension, the position projection is a constant (uniform) distribution. Since :math:`u_x` and :math:`v_x` are independently and uniformly distributed on :math:`[-1, 1]` , after integrating over :math:`v_x`:

    .. math::

       \rho(u_x) = \frac{1}{2} = \mathrm{const} \propto (1-u_x^2)^{0}

    i.e., the 1D projection power is :math:`0` .

    Consequently, the intrinsic :math:`x-y` density is uniform on a rectangle with half-widths :math:`\sqrt{3\varepsilon_x\beta_x}` and :math:`\sqrt{3\varepsilon_y\beta_y}`. At nonzero Twiss alpha, the physical phase-space squares become parallelograms and the momentum projections need not be uniform. Dispersion, subsequent transport and superposition of injection turns can also change the spatial density. The old ``uniform`` type has been replaced by ``uniform-real`` and is no longer accepted.


  - **uniform-phase distribution**

    Each transverse phase-space ellipse is filled uniformly and the two planes are sampled independently. With :math:`\gamma_u=(1+\alpha_u^2)/\beta_u`, define the Courant--Snyder invariant and action by

    .. math::

       I_u=\gamma_u u^2+2\alpha_u u p_u+\beta_u p_u^2=2J_u,
       \qquad u\in\{x,y\}.

    The support is the product of two filled ellipses:

    .. math::

       I_x\le4\varepsilon_x,\qquad I_y\le4\varepsilon_y.

    Direct area sampling uses independent :math:`U_u\sim\mathcal U(0,1)` and :math:`\theta_u\sim\mathcal U(0,2\pi)`:

    .. math::

       r_u=\sqrt{4\varepsilon_u U_u},\qquad
       u=\sqrt{\beta_u}\,r_u\cos\theta_u,\qquad
       p_u=\frac{r_u}{\sqrt{\beta_u}}
       \left(\sin\theta_u-\alpha_u\cos\theta_u\right).

    The resulting centered covariance is :math:`\varepsilon_u\begin{pmatrix}\beta_u&-\alpha_u\\-\alpha_u&\gamma_u\end{pmatrix}`, so its RMS geometric emittance equals the input :math:`\varepsilon_u`. The boundary invariant is four times that value. Both normalized actions :math:`q_u=I_u/(4\varepsilon_u)` are independent and uniform on :math:`[0,1]`.

    The normalized-action formulas assume positive emittance in the corresponding plane. If :math:`\varepsilon_u=0`, that plane is generated at :math:`u=p_u=0`; the usual dispersion and injection offsets are added afterward.

    The spatial density has rectangular support but is not uniform. For :math:`a=2\sqrt{\varepsilon_x\beta_x}` and :math:`b=2\sqrt{\varepsilon_y\beta_y}`,

    .. math::

       \rho(x,y)=\frac{4}{\pi^2ab}
       \sqrt{1-\frac{x^2}{a^2}}\sqrt{1-\frac{y^2}{b^2}},
       \qquad |x|\le a,\quad |y|\le b,

    and it vanishes outside that rectangle. Each position projection is a semi-ellipse, with the same shape as the corresponding KV projection.

    This distribution can approximate a beam after two-plane painting when independent transverse actions are an appropriate assumption. It does not generate the painting orbit or enforce correlated/anti-correlated painting. Phase mixing in uncoupled linear optics randomizes phases without removing action correlations.

    A uniform-phase sample and a KV sample can have the same single-plane projections and RMS emittances, but their joint actions differ: uniform-phase fills :math:`0\le q_x,q_y\le1`, whereas KV satisfies :math:`q_x+q_y=1`. The 4D waterbag fills :math:`I_x/(6\varepsilon_x)+I_y/(6\varepsilon_y)\le1` instead. The ideal action correlation coefficients are respectively :math:`0`, :math:`-1` and :math:`-1/2`. Both uniform-real and uniform-phase have constant phase-space density within their own support; their names do not define mutually exclusive mathematical classes.


Longitudinal particle distribution
----------------------------------

Currently, the PASS program supports generating the following longitudinal particle distributions: **2D Gaussian distribution** , **coasting beam distribution** , **distribution matched to RF parameters - longitudinal bunch length RMS value** , **distribution matched to RF parameters - momentum spread RMS value** :

  - **2D Gaussian distribution (Gaussian)**

    In the :math:`z-\delta` phase space, longitudinal coordinates following a Gaussian distribution are generated. The particle distribution in longitudinal phase space uses a :math:`4\sigma` truncation, i.e., only particles satisfying:

    .. math::

      |z| \le 4\sigma_z

    are retained.

  - **Coasting beam distribution (Coasting)**

    In the :math:`z-\delta` phase space, longitudinal coordinates are generated where :math:`z` follows a uniform distribution and :math:`\delta` follows a Gaussian distribution. The uniform interval is [-sigma_z/2, sigma_z/2]; in this mode Sigma z (m) is its full width. Set sigma_z equal to the circumference for a full-ring distribution.

  - **Distribution matched to RF parameters - longitudinal bunch length RMS value (MatchZ)**

    In the :math:`z-\delta` phase space, longitudinal coordinates satisfying both the RF parameters and the longitudinal bunch length constraint ( :math:`\sigma_z` ) are generated. The particle distribution in longitudinal phase space uses a :math:`2\sigma` truncation, i.e., only particles satisfying:

    .. math::

       |z| \le 2\sigma_z

    are retained.

  - **Distribution matched to RF parameters - momentum spread RMS value (MatchDp)**

    In the :math:`z-\delta` phase space, longitudinal coordinates satisfying both the RF parameters and the momentum spread constraint ( :math:`\sigma_{\delta}` ) are generated. The particle distribution in longitudinal phase space uses a :math:`2\sigma` truncation, i.e., only particles satisfying:

    .. math::

       |z| \le 2\sigma_z

    are retained.


Matching solves for the normalized central moments of the continuous distribution over the full RF bucket to meet the requested RMS target. The momentum integral is evaluated analytically using incomplete gamma functions, followed by adaptive integration in z scaled by the distribution's natural width, with explicit interval splits to resolve narrow peaks. This improves moment accuracy without changing the distribution density, RF potential, or matching target. Particle sampling applies its truncation afterward, so the RMS of the final finite sample can still differ from that target.

RF-matched sampling also enforces a 0.9 bucket-Hamiltonian acceptance bound. Requested scales above the model maximum are reduced to 0.99 of that maximum. Together with the z cut, these restrictions mean the measured sample RMS need not equal the requested matching target.

Both matched distributions generate candidates in batches, uniformly over the
same RF-bucket bounding rectangle. Each candidate consumes the same three
uniform random draws, in the same order, for z, momentum deviation and the
acceptance threshold. A batch never exceeds the number of particles still
needed, so it cannot consume surplus candidates after filling the bunch.
Where compatible, a checked MT19937 state transfer enables NumPy to generate
the existing Python random stream in bulk and then restores the advanced state,
including the cached Gaussian value. Otherwise, sampling uses the Python random
generator directly. The seed semantics and subsequent random stream are retained.

A momentum-only upper bound avoids evaluating the RF potential for candidates
that must be rejected. In the stable single-harmonic bucket, write the positive
Hamiltonian as

.. math::

   \mathcal{E}=\operatorname{sgn}(H_{\max})H
      =U(z)+K\delta^2,\qquad U(z)\ge0,\qquad
   K=\pi h f_0|\eta|>0,

where :math:`\delta=(P-P_0)/P_0` and :math:`f_0=\beta c/C`. With
:math:`T=|H_0|>0` and :math:`B=|H_{\max}|>0`, the existing acceptance density obeys

.. math::

   \psi(z,\delta)=
   \frac{e^{-\mathcal{E}/T}-e^{-B/T}}{1-e^{-B/T}}
   \le e^{-\mathcal{E}/T}\le e^{-K\delta^2/T}.

A candidate whose existing random threshold exceeds this upper bound is already
ineligible under the full density. The implementation allows a conservative
roundoff margin and falls back to the full check when the numerical conditions
for the bound are unsuitable. Remaining candidates undergo the original density
and Hamiltonian checks; the existing z cut can also be checked early. This changes
the evaluation cost, while retaining the matching target, density and cutoffs.

.. _en-injection-matching-phase:

RF phase and charge sign in matching
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For ``matchz`` and ``matchdp``, ``RF Phase (rad)`` is the physical RF waveform
phase at the reference arrival event at the matching RF location. For the waveform
in :doc:`element/rfcavity`, this means
:math:`\phi_s=\theta(t_s)=2\pi\int_0^{t_s}f(t)\,dt+\phi(t_s)`, including its clock
phase, rather than the phase-offset parameter alone. The matching input describes
this chosen event explicitly; Injection does not infer it from a tracked centroid
or add a phase from the nominal grouping coordinate ``z_center``.

The existing matching model is a frozen, single-harmonic, small-relative-momentum
model. With :math:`\delta=(P-P_0)/P_0`, :math:`\eta=\gamma_t^{-2}-\gamma^{-2}`,
and :math:`\phi=\phi_s-2\pi h z_{\mathrm{rel}}/C`, its equations are

.. math::

   \frac{d\phi}{dN}=2\pi h\eta\delta,\qquad
   \frac{d\delta}{dN}=\frac{q_rV}{\beta^2 E_r}
   \left(\sin\phi-\sin\phi_s\right),\qquad
   Q_s^2=-\frac{h\eta q_rV\cos\phi_s}{2\pi\beta^2E_r}>0.

Here :math:`q` is the signed charge number in units of the elementary charge,
:math:`V` is the signed input voltage, and :math:`E` is total energy per particle
in eV. For :math:`A=N_p+N_n>0`, use :math:`q_r=q/A` and :math:`E_r=E/A`;
for electrons and positrons (:math:`A=0`), use :math:`q_r=q` and :math:`E_r=E`.
The stable-phase condition is therefore :math:`qV\eta\cos\phi_s<0`.
For example, when :math:`V>0` and :math:`\eta>0`, electrons are stable at physical
phase 0 and positive charges at physical phase :math:`\pi`. The bucket uses the
lower of the two adjacent saddle barriers on the branch containing this stable
phase. Charge-sign handling does not change the matching distribution or add
multi-harmonic, ramp, radiation, or collective-field matching.

Older negative-charge Injection inputs that manually added :math:`\pi` to
compensate for unsigned charge must remove that compensation and supply the
physical phase. The :doc:`GUI RF-bucket tool <gui_tools>` keeps its separate
effective-phase convention: when :math:`qV<0`, its phase is the physical phase
plus :math:`\pi` modulo :math:`2\pi`. That GUI input convention is unchanged.

Multi-bunch Longitudinal Coordinates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The source distribution uses :math:`z_s=\beta_s c(T_s-t_i)`. The prescribed
machine clock, injection turn and slot select its reference event; an explicit
initial time is also supported, as described in :ref:`en-reference-clock`.
Before writing to the destination bunch, PASS transforms

.. math::

   z_d=\frac{\beta_d}{\beta_s}z_s+\beta_d c(T_d-T_s).

Mechanical momenta are rebased at the same time. Physical time and momentum
are preserved; z is never folded. RF samples :math:`T_d-z_d/(\beta_d c)` directly.

The nominal slot position is computed as ``harmonic_id*C/harmonic_number``
when writing logs or output; no ``bunch.z_center`` attribute is stored.
``ZCenter``/``zCenter`` output fields record this derived metadata.
The diagrams below use ``z_center`` for the same nominal position. This is
distinct from ``slice_table['z_center']``, which stores each slice interval's
center for slicing and wake calculations.

For a distribution matched at an RF position :math:`s_{rf}` after injection,
initialization retains the linear back-propagation
:math:`z(0)=z(s_{rf})+\eta s_{rf}\delta`, where
:math:`\eta=1/\gamma_t^2-1/\gamma^2`. This is a declared linear distribution
approximation, not an exact finite-amplitude transport map.

Bunch filling scheme
~~~~~~~~~~~~~~~~~~~~

.. note::

   The bunch ID ( ``bunch_id`` ) is strictly numbered starting from 0 with a step of 1, determined by the key names ``bunch0`` , ``bunch1`` , ... in the input file. The number of bunches is determined by the number of ``bunch`` keys in the input file.

   ``harmonic_id`` values must be unique and cover :math:`0,1,\ldots,h_{\mathrm{group}}-1` exactly. The number of declared bunches therefore equals ``Harmonic Number``. An unfilled slot is represented by a declared bunch with zero macro particles. The GUI fills missing slots with these empty declarations automatically.

   - **Full filling**: every group contains particles, with centers at :math:`0,C/h_{\mathrm{group}},\ldots,(h_{\mathrm{group}}-1)C/h_{\mathrm{group}}`
   - **Partial filling**: retain the complete group-index set and assign zero macro particles to the unfilled slots

A runtime slot is empty only when its allocated particle interval has zero
length (``start_idx == end_idx``). Particle calculations and per-bunch monitor
files are skipped for such slots. Pending injection reservations and lost
particles remain allocated records: zero surviving particles does not make a
bunch empty, and its loss statistics continue to be recorded. A later
``SortBunch`` or ``ReorganizeBunch`` can fill an empty slot, which then participates
normally. Lightweight reference-time/energy updates and shared effect timing
remain active for empty slots so that subsequent regrouping retains valid
reference states.

The figure below illustrates bunch grouping around a ring of circumference :math:`C`. The marked points are nominal slots :math:`z_{\mathrm{center}}`, and group indices increase clockwise. The upper figure shows full filling for :math:`h_{\mathrm{group}}=4`; the lower figure shows partial filling for :math:`h_{\mathrm{group}}=5`, with groups 1, 3, and 4 represented by empty bunches:

.. raw:: html

  <div style="text-align: center">
  <svg width="400" height="420" xmlns="http://www.w3.org/2000/svg">
    <rect width="400" height="420" fill="#1a1a2e"/>

    <text x="200" y="25" fill="#e0e0e0" font-size="15" font-weight="bold" text-anchor="middle" font-family="sans-serif">h_group=4: full filling</text>

    <!-- Ring -->
    <circle cx="200" cy="220" r="140" fill="none" stroke="#555" stroke-width="2"/>

    <!-- Group boundaries halfway between centers -->
    <line x1="200" y1="220" x2="299" y2="319" stroke="#444" stroke-width="1" stroke-dasharray="4,3"/>
    <line x1="200" y1="220" x2="101" y2="319" stroke="#444" stroke-width="1" stroke-dasharray="4,3"/>
    <line x1="200" y1="220" x2="101" y2="121" stroke="#444" stroke-width="1" stroke-dasharray="4,3"/>
    <line x1="200" y1="220" x2="299" y2="121" stroke="#444" stroke-width="1" stroke-dasharray="4,3"/>

    <!-- Group centers are 0, C/4, C/2, and 3C/4 clockwise. -->

    <!-- z=0 ideal particle marker (right side of ring) -->
    <circle cx="340" cy="220" r="6" fill="#00d2ff" stroke="#00d2ff" stroke-width="2"/>
    <text x="352" y="215" fill="#00d2ff" font-size="13" font-weight="bold" font-family="monospace">origin</text>

    <!-- hid=0: z_center=0, right -->
    <circle cx="340" cy="220" r="10" fill="#e94560" stroke="#e94560" stroke-width="2"/>
    <text x="365" y="245" fill="#e94560" font-size="12" text-anchor="middle" font-family="monospace">group 0</text>
    <text x="365" y="261" fill="#e94560" font-size="12" text-anchor="middle" font-family="monospace">hid=0</text>
    <text x="365" y="277" fill="#e94560" font-size="12" text-anchor="middle" font-family="monospace">bunch 0</text>
    <text x="365" y="293" fill="#888" font-size="11" text-anchor="middle" font-family="monospace">0</text>

    <!-- hid=1: z_center=C/4, bottom -->
    <circle cx="200" cy="360" r="10" fill="#e94560" stroke="#e94560" stroke-width="2"/>
    <text x="165" y="326" fill="#e94560" font-size="12" text-anchor="middle" font-family="monospace">group 1</text>
    <text x="165" y="342" fill="#e94560" font-size="12" text-anchor="middle" font-family="monospace">hid=1</text>
    <text x="165" y="358" fill="#e94560" font-size="12" text-anchor="middle" font-family="monospace">bunch 1</text>
    <text x="165" y="374" fill="#888" font-size="11" text-anchor="middle" font-family="monospace">C/4</text>

    <!-- hid=2: z_center=C/2, left -->
    <circle cx="60" cy="220" r="10" fill="#e94560" stroke="#e94560" stroke-width="2"/>
    <text x="35" y="245" fill="#e94560" font-size="12" text-anchor="middle" font-family="monospace">group 2</text>
    <text x="35" y="261" fill="#e94560" font-size="12" text-anchor="middle" font-family="monospace">hid=2</text>
    <text x="35" y="277" fill="#e94560" font-size="12" text-anchor="middle" font-family="monospace">bunch 2</text>
    <text x="35" y="293" fill="#888" font-size="11" text-anchor="middle" font-family="monospace">C/2</text>

    <!-- hid=3: z_center=3C/4, top -->
    <circle cx="200" cy="80" r="10" fill="#e94560" stroke="#e94560" stroke-width="2"/>
    <text x="235" y="82" fill="#e94560" font-size="12" text-anchor="middle" font-family="monospace">group 3</text>
    <text x="235" y="98" fill="#e94560" font-size="12" text-anchor="middle" font-family="monospace">hid=3</text>
    <text x="235" y="114" fill="#e94560" font-size="12" text-anchor="middle" font-family="monospace">bunch 3</text>
    <text x="235" y="130" fill="#888" font-size="11" text-anchor="middle" font-family="monospace">3C/4</text>

    <!-- Legend -->
    <circle cx="60" cy="400" r="7" fill="#e94560" stroke="#e94560" stroke-width="2"/>
    <text x="75" y="404" fill="#888" font-size="12" font-family="sans-serif">Filled bunch</text>
    <circle cx="190" cy="400" r="7" fill="none" stroke="#555" stroke-width="1.5" stroke-dasharray="3,2"/>
    <text x="205" y="404" fill="#888" font-size="12" font-family="sans-serif">Empty bucket</text>
    <circle cx="315" cy="400" r="6" fill="#00d2ff" stroke="#00d2ff" stroke-width="2"/>
    <text x="328" y="404" fill="#888" font-size="12" font-family="sans-serif">z_center=0</text>
  </svg>
  </div>

.. raw:: html

  <div style="text-align: center">
  <svg width="400" height="420" xmlns="http://www.w3.org/2000/svg">
    <rect width="400" height="420" fill="#1a1a2e"/>

    <text x="200" y="25" fill="#e0e0e0" font-size="15" font-weight="bold" text-anchor="middle" font-family="sans-serif">h_group=5: partial filling</text>

    <!-- Ring -->
    <circle cx="200" cy="220" r="140" fill="none" stroke="#555" stroke-width="2"/>

    <!-- Group boundaries halfway between the five centers. -->
    <line x1="200" y1="220" x2="313" y2="302" stroke="#444" stroke-width="1" stroke-dasharray="4,3"/>
    <!-- 36deg: x=200+140cos(36)=313, y=220+140sin(36)=302 -->
    <line x1="200" y1="220" x2="157" y2="353" stroke="#444" stroke-width="1" stroke-dasharray="4,3"/>
    <!-- -36deg: x=313, y=138 -->
    <line x1="200" y1="220" x2="60" y2="220" stroke="#444" stroke-width="1" stroke-dasharray="4,3"/>
    <!-- 108deg: x=200+140cos(108)=157, y=220+140sin(108)=353 -->
    <line x1="200" y1="220" x2="157" y2="87" stroke="#444" stroke-width="1" stroke-dasharray="4,3"/>
    <!-- -108deg: x=157, y=87 -->
    <line x1="200" y1="220" x2="313" y2="138" stroke="#444" stroke-width="1" stroke-dasharray="4,3"/>
    <!-- Five boundaries are halfway between adjacent group centers. -->

    <!-- Centers: 0, C/5, 2C/5, 3C/5, and 4C/5 clockwise. -->

    <!-- Laboratory-coordinate origin and group 0 center -->
    <circle cx="340" cy="220" r="6" fill="#00d2ff" stroke="#00d2ff" stroke-width="2"/>
    <text x="352" y="215" fill="#00d2ff" font-size="13" font-weight="bold" font-family="monospace">origin</text>

    <!-- hid=0: z_center=0, filled -->
    <circle cx="340" cy="220" r="10" fill="#00d2ff" stroke="#00d2ff" stroke-width="2"/>
    <text x="370" y="245" fill="#00d2ff" font-size="12" text-anchor="middle" font-family="monospace">group 0</text>
    <text x="370" y="261" fill="#00d2ff" font-size="12" text-anchor="middle" font-family="monospace">hid=0</text>
    <text x="370" y="277" fill="#00d2ff" font-size="12" text-anchor="middle" font-family="monospace">bunch 0</text>
    <text x="370" y="293" fill="#888" font-size="11" text-anchor="middle" font-family="monospace">0</text>

    <!-- hid=1: z_center=C/5, empty -->
    <circle cx="243" cy="353" r="10" fill="none" stroke="#555" stroke-width="1.5" stroke-dasharray="3,2"/>
    <text x="275" y="332" fill="#666" font-size="12" text-anchor="middle" font-family="monospace">group 1</text>
    <text x="275" y="348" fill="#666" font-size="12" text-anchor="middle" font-family="monospace">hid=1</text>
    <text x="275" y="364" fill="#555" font-size="11" font-family="monospace">empty bunch</text>
    <text x="275" y="380" fill="#888" font-size="11" font-family="monospace">C/5</text>

    <!-- hid=2: z_center=2C/5, filled -->
    <circle cx="87" cy="302" r="10" fill="#00d2ff" stroke="#00d2ff" stroke-width="2"/>
    <text x="52" y="270" fill="#00d2ff" font-size="12" text-anchor="middle" font-family="monospace">group 2</text>
    <text x="52" y="286" fill="#00d2ff" font-size="12" text-anchor="middle" font-family="monospace">hid=2</text>
    <text x="52" y="318" fill="#00d2ff" font-size="12" text-anchor="middle" font-family="monospace">bunch 2</text>
    <text x="52" y="334" fill="#888" font-size="11" text-anchor="middle" font-family="monospace">2C/5</text>

    <!-- hid=3: z_center=3C/5, empty -->
    <circle cx="87" cy="138" r="10" fill="none" stroke="#555" stroke-width="1.5" stroke-dasharray="3,2"/>
    <text x="52" y="106" fill="#666" font-size="12" text-anchor="middle" font-family="monospace">group 3</text>
    <text x="52" y="122" fill="#666" font-size="12" text-anchor="middle" font-family="monospace">hid=3</text>
    <text x="52" y="154" fill="#555" font-size="11" font-family="monospace">empty bunch</text>
    <text x="52" y="170" fill="#888" font-size="11" font-family="monospace">3C/5</text>

    <!-- hid=4: z_center=4C/5, empty -->
    <circle cx="243" cy="87" r="10" fill="none" stroke="#555" stroke-width="1.5" stroke-dasharray="3,2"/>
    <text x="275" y="70" fill="#666" font-size="12" text-anchor="middle" font-family="monospace">group 4</text>
    <text x="275" y="86" fill="#666" font-size="12" text-anchor="middle" font-family="monospace">hid=4</text>
    <text x="275" y="102" fill="#555" font-size="11" font-family="monospace">empty bunch</text>
    <text x="275" y="118" fill="#888" font-size="11" font-family="monospace">4C/5</text>

    <!-- Legend -->
    <circle cx="60" cy="400" r="7" fill="#00d2ff" stroke="#00d2ff" stroke-width="2"/>
    <text x="75" y="404" fill="#888" font-size="12" font-family="sans-serif">Filled bunch</text>
    <circle cx="190" cy="400" r="7" fill="none" stroke="#555" stroke-width="1.5" stroke-dasharray="3,2"/>
    <text x="205" y="404" fill="#888" font-size="12" font-family="sans-serif">Empty bucket</text>
    <circle cx="315" cy="400" r="6" fill="#00d2ff" stroke="#00d2ff" stroke-width="2"/>
    <text x="328" y="404" fill="#888" font-size="12" font-family="sans-serif">z_center=0</text>
  </svg>
  </div>

Dispersion coupling
~~~~~~~~~~~~~~~~~~~

If the injection point has dispersion functions :math:`D_x` and :math:`D_{px}` , then after generating the transverse distribution, dispersion coupling is automatically applied:

.. math::

  x \leftarrow x + D_x \cdot \delta, \quad p_x \leftarrow p_x + D_{px} \cdot \delta

where :math:`\delta` is the particle's momentum deviation. This ensures that the particle distribution and the longitudinal momentum spread are physically self-consistent.


Momentum deviation
~~~~~~~~~~~~~~~~~~

During injection, an average momentum offset :math:`\delta_0` can be applied to the entire bunch. When the particle distribution is generated, :math:`\delta` follows a distribution with mean 0 (such as a Gaussian distribution :math:`\delta \sim \mathcal{N}(0, \sigma_\delta)` ). After applying the offset, it becomes :math:`\delta \sim \mathcal{N}(\delta_0, \sigma_\delta)` , i.e., the distribution center shifts from 0 to :math:`\delta_0` . :math:`\delta_0` is an additive quantity, not the total :math:`\delta` of the particle. This is used to simulate scenarios such as injection energy offset and reference momentum offset.

Two input methods are supported (mutually exclusive; if both are non-zero, an error is raised):

  - **Momentum deviation** ( ``Momentum Offset dp`` ): directly provides :math:`\delta_0` (dimensionless, relative to the reference momentum deviation)
  - **Kinetic energy offset** ( ``Kinetic Energy Offset (eV)`` ): provides :math:`\Delta E` (in eV), internally converted to :math:`\delta_0`

**Exact conversion formula**

The conversion from kinetic energy offset :math:`\Delta E` to momentum deviation :math:`\delta_0` uses the exact relativistic energy-momentum relation:

.. math::

  E^2 = p^2 + m_0^2

where :math:`E` is the total energy ( :math:`E = E_k + m_0` ), :math:`p` is the momentum, and :math:`m_0` is the rest mass. The parameters of the reference particle (no deviation) are:

.. math::

  E_0 = E_k + m_0, \quad p_0 = \sqrt{E_0^2 - m_0^2}

After applying the kinetic energy offset :math:`\Delta E` , the particle's total energy becomes :math:`E_1 = E_0 + \Delta E` , and the corresponding momentum is:

.. math::

  p_1 = \sqrt{E_1^2 - m_0^2} = \sqrt{(E_0 + \Delta E)^2 - m_0^2}

Therefore, the momentum deviation is:

.. math::

  \delta_0 = \frac{p_1}{p_0} - 1 = \frac{\sqrt{(E_0 + \Delta E)^2 - m_0^2}}{\sqrt{E_0^2 - m_0^2}} - 1

This formula is **fully exact** , with no approximations, and is consistent with the exact :math:`E^2 = p^2 + m_0^2` transformation used in the RF cavity.

**First-order linearization approximation**

For the formula :math:`\delta_0 = p_1/p_0 - 1` , a first-order Taylor expansion is performed at :math:`\Delta E \to 0` . From :math:`E \, dE = p \, dp` we get:

.. math::

  dE = \frac{p}{E} \, dp = \beta \, dp \quad \Longrightarrow \quad dp = \frac{dE}{\beta}

where :math:`\beta = p_0 c / E_0` is the reference particle velocity. Since in PASS :math:`\delta = \Delta p / p_0` is the relative momentum deviation, the reference momentum :math:`p_0 = \beta \gamma m_0 = \beta E_0` , therefore:

.. math::

  \delta_0 \approx \frac{\Delta E}{\beta^2 \, E_0}

This approximation truncates :math:`O(\delta_0^2)` and higher-order terms. It has sufficient accuracy for small deviations, but significant errors for large deviations.

**Comparison of exact and approximate formulas**

The following table uses a proton ( :math:`E_k = 45` MeV , :math:`\beta = 0.299` ) as an example to show the differences between the two formulas at different :math:`\Delta E` values:

.. list-table::
  :header-rows: 1
  :widths: 20 25 25 20

  * - :math:`\Delta E` (eV)
    - Exact :math:`\delta_0`
    - Approximate :math:`\delta_0`
    - Relative error
  * - 1,000
    - 1.137126e-5
    - 1.137132e-5
    - 0.000005%
  * - 10,000
    - 1.137073e-4
    - 1.137132e-4
    - 0.000052%
  * - 100,000
    - 1.136544e-3
    - 1.137132e-3
    - 0.000517%
  * - 1,000,000
    - 1.131311e-2
    - 1.137132e-2
    - 0.0514%
  * - 10,000,000
    - 1.084146e-1
    - 1.137132e-1
    - 4.89%
  * - 50,000,000
    - 4.717485e-1
    - 5.685659e-1
    - 20.5%

For small deviations ( :math:`\Delta E < 100` keV ), the two formulas have almost no difference, but for large deviations (e.g., :math:`\Delta E > 1` MeV ), the linear approximation error exceeds 0.05%, and at :math:`\Delta E = 50` MeV the error reaches 20%. PASS uses the exact formula to cover large deviation scenarios.

**Application order**

The momentum deviation :math:`\delta_0` is applied to each particle's :math:`\delta` before the longitudinal offset:

.. math::

  \delta \leftarrow \delta + \delta_0

Therefore, the subsequent rf\_position back-propagation ( :math:`z \leftarrow z + \eta \, s_{\text{rf}} \, \delta` ) and dispersion coupling ( :math:`x \leftarrow x + D_x \, \delta` ) both use the :math:`\delta` value that includes :math:`\delta_0` , ensuring physical self-consistency.


Distribution selection
----------------------

Based on the input file above, a bunch with a Gaussian distribution in the transverse direction and a MatchZ distribution in the longitudinal direction will be generated. By modifying the following two parameter lines, the type of generated bunch distribution can be adjusted:

.. code-block:: json

  "Transverse dist": "gaussian",
  "Longitudinal dist": "matchz"

The values for the transverse distribution are: ``gaussian`` , ``kv`` , ``waterbag`` , ``parabolic`` , ``uniform-real`` , ``uniform-phase`` , and the values for the longitudinal distribution are: ``gaussian`` , ``coasting`` , ``matchz`` , ``matchdp`` .

When generating longitudinal gaussian and coasting distributions, RF-related parameters are not required. When generating matchz and matchdp distributions, RF parameters must be provided.


1D projection theoretical curves
--------------------------------

The figure below shows the theoretical position projections of uniform-real, uniform-phase, KV, waterbag and parabolic distributions. All curves are normalized to :math:`\int_{-1}^{1} \rho(u) \, du = 1`, with position divided by its support half-width: :math:`u\in[-1,1]`. The uniform-phase and KV curves coincide. The increasing power trend from uniform-real (flat-top) to parabolic (peaked) can be clearly seen.

.. figure:: images_injection/transverse_position_projection_theory.png
  :alt: 1D projections of transverse distributions
  :width: 80%
  :align: center

  Figure 1. 1D projections of transverse distributions (theory)

Simulation results
------------------

Below, we show the simulated particle distribution figures obtained by keeping the Twiss, emittance, RF, and other parameters in the above input file unchanged and only changing the distribution type.

- Transverse Gaussian distribution:

.. figure:: images_injection/ex_beam0_bunch0_100000_hor_gaussian_longi_matchz_Dx_0.0_injection_x-px.png
  :alt: Gaussian x-px
  :width: 100%
  :align: center

  Figure 2. Transverse gaussian distribution: x-px

.. figure:: images_injection/ex_beam0_bunch0_100000_hor_gaussian_longi_matchz_Dx_0.0_injection_y-py.png
  :alt: Gaussian y-py
  :width: 100%
  :align: center

  Figure 3. Transverse gaussian distribution: y-py

.. figure:: images_injection/ex_beam0_bunch0_100000_hor_gaussian_longi_matchz_Dx_0.0_injection_x-y.png
  :alt: Gaussian x-y
  :width: 100%
  :align: center

  Figure 4. Transverse gaussian distribution: x-y

- Transverse KV distribution:

.. figure:: images_injection/ex_beam0_bunch0_100000_hor_kv_longi_matchz_Dx_0.0_injection_x-px.png
  :alt: kv x-px
  :width: 100%
  :align: center

  Figure 5. Transverse KV distribution: x-px

.. figure:: images_injection/ex_beam0_bunch0_100000_hor_kv_longi_matchz_Dx_0.0_injection_y-py.png
  :alt: kv y-py
  :width: 100%
  :align: center

  Figure 6. Transverse KV distribution: y-py

.. figure:: images_injection/ex_beam0_bunch0_100000_hor_kv_longi_matchz_Dx_0.0_injection_x-y.png
  :alt: kv x-y
  :width: 100%
  :align: center

  Figure 7. Transverse KV distribution: x-y

- Transverse waterbag distribution:

.. figure:: images_injection/ex_beam0_bunch0_100000_hor_waterbag_longi_matchz_Dx_0.0_injection_x-px.png
  :alt: waterbag x-px
  :width: 100%
  :align: center

  Figure 8. Transverse waterbag distribution: x-px

.. figure:: images_injection/ex_beam0_bunch0_100000_hor_waterbag_longi_matchz_Dx_0.0_injection_y-py.png
  :alt: waterbag y-py
  :width: 100%
  :align: center

  Figure 9. Transverse waterbag distribution: y-py

.. figure:: images_injection/ex_beam0_bunch0_100000_hor_waterbag_longi_matchz_Dx_0.0_injection_x-y.png
  :alt: waterbag x-y
  :width: 100%
  :align: center

  Figure 10. Transverse waterbag distribution: x-y

- Transverse parabolic distribution:

.. figure:: images_injection/ex_beam0_bunch0_100000_hor_parabolic_longi_matchz_Dx_0.0_injection_x-px.png
  :alt: parabolic x-px
  :width: 100%
  :align: center

  Figure 11. Transverse parabolic distribution: x-px

.. figure:: images_injection/ex_beam0_bunch0_100000_hor_parabolic_longi_matchz_Dx_0.0_injection_y-py.png
  :alt: parabolic y-py
  :width: 100%
  :align: center

  Figure 12. Transverse parabolic distribution: y-py

.. figure:: images_injection/ex_beam0_bunch0_100000_hor_parabolic_longi_matchz_Dx_0.0_injection_x-y.png
  :alt: parabolic x-y
  :width: 100%
  :align: center

  Figure 13. Transverse parabolic distribution: x-y

- Transverse uniform-real distribution:

The uniform-real and uniform-phase figures below, and their joint-action comparison, use the actual HDF5 injection output of ``example/01_generate_distribution`` (the ``transverse`` case), with 100,000 particles per distribution and Gaussian longitudinal coordinates. Their transverse inputs are :math:`\varepsilon_x=200` mm mrad, :math:`\varepsilon_y=100` mm mrad, :math:`\beta_x=\beta_y=0.5` m, :math:`\alpha_x=-2.614303952`, :math:`\alpha_y=1.57442348` and zero dispersion.

.. figure:: images_injection/example01_uniform-real_x-px.png
  :alt: uniform-real x-px
  :width: 100%
  :align: center

  Figure 14. Transverse uniform-real distribution: x-px

.. figure:: images_injection/example01_uniform-real_y-py.png
  :alt: uniform-real y-py
  :width: 100%
  :align: center

  Figure 15. Transverse uniform-real distribution: y-py

.. figure:: images_injection/example01_uniform-real_x-y.png
  :alt: uniform-real x-y
  :width: 100%
  :align: center

  Figure 16. Transverse uniform-real distribution: x-y

- Transverse uniform-phase distribution:

.. figure:: images_injection/example01_uniform-phase_x-px.png
  :alt: uniform-phase x-px from actual PASS output
  :width: 100%
  :align: center

  Figure 17. Transverse uniform-phase distribution: x-px

.. figure:: images_injection/example01_uniform-phase_y-py.png
  :alt: uniform-phase y-py from actual PASS output
  :width: 100%
  :align: center

  Figure 18. Transverse uniform-phase distribution: y-py

.. figure:: images_injection/example01_uniform-phase_x-y.png
  :alt: uniform-phase x-y from actual PASS output
  :width: 100%
  :align: center

  Figure 19. Transverse uniform-phase distribution: x-y; rectangular support with nonuniform density.

.. figure:: images_injection/example01_transverse_joint_actions.png
  :alt: Comparison of joint transverse actions from actual PASS output
  :width: 100%
  :align: center

  Figure 20. Joint actions :math:`q_x=I_x/(4\varepsilon_x)` and :math:`q_y=I_y/(4\varepsilon_y)`. Red boundaries mark the uniform-phase square, waterbag triangle and KV line. Color gives measured particle counts per bin on one shared logarithmic scale.

- Longitudinal MatchZ distribution:

.. figure:: images_injection/ex_beam0_bunch0_100000_hor_gaussian_longi_matchz_Dx_0.0_injection_z-pz.png
  :alt: MatchZ z-pz
  :width: 100%
  :align: center

  Figure 21. Longitudinal matchz distribution: z-pz

- Longitudinal MatchDp distribution:

.. figure:: images_injection/ex_beam0_bunch0_100000_hor_gaussian_longi_matchdp_Dx_0.0_injection_z-pz.png
  :alt: MatchDp z-pz
  :width: 100%
  :align: center

  Figure 22. Longitudinal matchdp distribution: z-pz

- Longitudinal Gaussian distribution:

.. figure:: images_injection/ex_beam0_bunch0_100000_hor_gaussian_longi_gaussian_Dx_0.0_injection_z-pz.png
  :alt: Gaussian z-pz
  :width: 100%
  :align: center

  Figure 23. Longitudinal gaussian distribution: z-pz

- Longitudinal Coasting distribution:

.. figure:: images_injection/ex_beam0_bunch0_100000_hor_gaussian_longi_coasting_Dx_0.0_injection_z-pz.png
  :alt: coasting z-pz
  :width: 100%
  :align: center

  Figure 24. Longitudinal coasting distribution: z-pz

Initial distribution output format
----------------------------------

When ``save_init_dist`` is enabled, each ``BunchConfig`` accepts
``output_format="hdf5"`` (default, uncompressed),
``"hdf5-gzip1"`` (gzip-1 + shuffle), or ``"tfs"``. The JSON key is
``"Output format"`` inside the corresponding ``bunchN`` block.
This selects the initial-distribution output only; loading detects the
input format from its extension. See :doc:`monitor/table_output`.

At each source's last scheduled injection event, after all sources scheduled at
that event have been injected, snapshots are saved for the current bunches that
contain this source's particle IDs, including its lost records. Saving is not
delayed until other sources finish on future turns. A source split across several
current bunches produces one file per bunch, so each file has one consistent
current reference. Each snapshot contains the entire current bunch, including
other sources and zero-tag reservations for their future batches; rows are not
filtered by original source. Empty former slots do not produce snapshots.
The ordinary unchanged-group filename is retained. After a source moves, splits,
or changes grouping grid, ``_groupN`` identifies the current bunch in each filename.
With multi-turn injection, earlier batches may already have
been transported or lost; this file does not preserve each particle's birth
coordinates. ParticleMonitor captures those coordinates separately at each
injection event for DA analysis. Loading a distribution reads its six coordinate
columns as a new incoming distribution; saved tags, loss history and reference
metadata are not a beam-state restore operation.

Saving first writes a complete private temporary file and then publishes it
without overwriting an existing destination. An existing snapshot or input
distribution at that path is preserved and reported as an error. A failed save
can be retried at the interrupted injection event without injecting the same
batch again. Successfully published group files are retained and skipped on
retry; the source is complete only after every required group has been saved.
If publication succeeds before an exception is delivered, file identity confirms
the owned complete snapshot so a retry does not mistake it for an unrelated
existing file. Tracking must remain paused at that event until the save succeeds.

Snapshot headers ``Ek`` and ``m0`` describe the current bunch reference;
``InjectionKineticEnergy`` retains the incoming source energy used for generation.
``ReferenceArrivalTime`` (s), ``ReferenceBeta`` and ``ReferenceMomentum``
(eV/c, per nucleon for ions) describe the reference at the post-injection save
event. Thus live-particle momentum is ``ReferenceMomentum * (1 + dp)`` and
arrival time is ``ReferenceArrivalTime - z / (ReferenceBeta * c)``.
``HarmonicId``, ``HarmonicNumber`` and ``ZCenter`` (m) record the current grouping;
``BunchId`` identifies the current bunch, while ``SourceBunchId``,
``SourceHarmonicId`` and ``SourceHarmonicNumber`` retain the original injection
source identity. The saved ``z`` remains ``z_rel``. These reference values apply only to live
particles: lost rows retain coordinates from their loss event. Other generation
settings such as emittance and Twiss parameters are not measured snapshot moments.

HDF5 loading reads only the current batch's six coordinate slices and closes
the file after each batch. TFS loading caches column indices and byte offsets
at batch boundaries, then reads only the requested batch; file-size or
modification-time changes invalidate that cache. Neither path retains an open
file handle or caches the complete coordinate table. ``sequential`` advances
through the source rows; ``repeat`` restarts at the first row for each batch.

Preflight validation also scans HDF5 and TFS distributions in bounded blocks,
including rows beyond the first injection batch. It checks the coordinate
columns, finite values, physical longitudinal momentum and total row count,
and caches only counts and diagnostics rather than the complete coordinate
table. Explicit inserted-particle files use the same bounded preflight check;
their runtime insertion still loads the requested complete first-batch input.
