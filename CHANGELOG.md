# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.4] - 2026-12-29

### Added

- Optional particle-level Thomas–BMT spin tracking on CPU and supported GPU element maps, with `SpinMonitor` CSV output.
- Electric Exciter and magnetic ACDipole, Kicker and Bump spin maps on CPU and GPU.
- Time tables for signed Exciter kick amplitudes in all four excitation modes, with table editing in the GUI.
- Support for specifying a fixed solenoid field (`Bz`) or field integral (`BL`).

### Changed

- Preflight now checks the positions and execution order of thin kicks and bunch regrouping. Orbit-only runs warn about early execution. Spin tracking also rejects unreachable sampling positions and gaps or overlaps in the preceding transport.

### Fixed

- Corrected zero-field bend coordinate rotations and weak-field cancellation, magnetic spin phases and edge terms, and treatment of individual losses.
- Restored symmetric spin integration for SBend field errors in both rot-kick-rot and drift-kick-drift maps.
- Recorded nonphysical forward momenta as losses at thin magnetic lenses, drives, RF cavities and quadrupole matrix segments, with either spin setting.
- Corrected RF and ACDipole sampling at waveform endpoints.
- Prevented accumulated rounding errors in reference flight times from shifting time gates.
- Aligned GPU bend and solenoid thresholds with CPU tracking and removed an extra float32 rounding step in thin GPU kickers.

---

## [0.6.3] - 2026-11-13

### Added

- Extended electron-cloud models and transverse response analysis.
- Command-line parameter overrides and custom run names.
- `ideal_z` excitation for Exciter and ACDipole.

### Changed

- Switched `.passproj` files to editable JSON and simplified output directories and filenames.
- Improved GUI editing, plotting, responsiveness, and distribution generation speed.
- Included GUI dependencies by default and simplified installation to `cpu` and `gpu` options.

### Fixed

- Corrected empty-bunch handling, particle IDs after fringe losses, and injection snapshots after regrouping.
- Improved data conversion and file saving reliability.

### Removed

- Automatic StatMonitor CSV output. Use HDF5 or TFS.
- The `gui`, `cuda`, and `conversion` installation extras.

---

## [0.6.2] - 2026-10-28

### Added

- ACDipole excitation and fringe-field maps for quadrupole, sextupole, octupole, and multipole magnets.
- MAD-X sequence/LINE import and configurable BPM monitors.
- Turn-window control for kickers.

### Changed

- Improved GUI import, plotting, editing, and input validation.
- Included command names in StatMonitor output filenames.

### Fixed

- Corrected RF-bucket matching and MAD-X energy-per-nucleon conversion.
- Corrected equal-particle slicing and slice widths for nearly identical longitudinal coordinates.
- Improved drift precision and longitudinal dispersion handling in Twiss transport.

### Removed

- The `equal_charge` slicer alias; use `equal_particle`.

---

## [0.6.1] - 2026-10-09

### Added

- Transverse `uniform-phase` distribution with independently uniform phase-space ellipses in both planes.

### Changed

- Renamed the transverse `uniform` distribution to `uniform-real`; old inputs must use the new name.

---

## [0.6.0] - 2026-10-08

### Added

- Slow-extraction particle collection and spill monitoring, with CPU and GPU support.
- Standalone FFT, refined FFT, and frequency-map analysis with a GUI workspace.
- Dynamic-aperture scans, particle-file injection, and analysis and export tools.
- Bunch-by-bunch transverse feedback with FIR design tools and a GUI coefficient generator.
- HIAF RF data conversion and an exciter voltage-to-kick-angle calculator.
- Unified `pass-run` command-line interface for JSON inputs and saved projects, without GUI dependencies.

### Changed

- Consolidated ParticleMonitor output into one file per monitor and beam, including injection coordinates; ParticleMonitor and Injection now default to uncompressed HDF5.
- Derived the design reference clock automatically from injection and RF settings; old inputs must remove `Reference clock`.
- Replaced exciter voltage, gap, and length inputs with `Kick angle (rad)`.
- Used tabulated ion masses in tracking and improved GPU execution, data reading, and input validation.

### Fixed

- Corrected MAD-X dispersion and chromaticity conversion to momentum deviation.
- Preserved exciter phase continuity across frequency-sweep periods.
- Protected existing output and committed history, and corrected injection snapshot handling.

### Removed

- Joint beam-beam checkpoint save/restore and stopped-run continuation.

---

## [0.5.0] - 2026-10-03

### Added

- Beam-beam, electron-cloud, intrabeam scattering, and electron-cooling simulations.
- Magnetic field and alignment errors.
- Time-dependent magnet strengths.
- HDF5/SDDS data conversion and wake-data import tools.

### Changed

- Standardized wake TFS input and default compressed HDF5 output.
- Updated RF time-window handling, GUI workflows, and wake-field performance.
- Updated dependencies and expanded documentation.

### Fixed

- Corrected periodic slicing and wake observation windows during acceleration.

---

## [0.4.0] - 2026-09-17

### Added

- Space-charge and wake-field simulations.
- GUI for configuration, validation, tracking, and analysis.
- Multi-turn injection, bump elements, and injection-painting example.
- Distribution and phase-advance monitors.

### Changed

- Improved RF timing, reference-state handling, and element tracking.
- Expanded documentation and examples.
- Raised the minimum Python version to 3.11.

---

## [0.3.0] - 2026-08-28

### Added
- Completed symplectic element-by-element and Twiss tracking for both CPU and GPU versions.

### Changed
- (None)

### Fixed
- (None)

### Removed
- (None)
