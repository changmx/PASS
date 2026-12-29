"""Surviving-bunch polarization and optional particle histories."""

import csv
from pathlib import Path

import numpy as np

from PASS.commands.command import Command
from PASS.para.schema.monitors import SpinMonitorItem
from PASS.utils.constants import const
from PASS.utils.table_io import _make_monitor_output_name


@Command.register("spinmonitor")
class SpinMonitor(Command):
    """CSV records in local (x,y,s); particle identifiers survive regrouping."""

    def __init__(self, beam_id, sim, **kwargs):
        aliases = {field.alias.casefold(): field.alias for field in SpinMonitorItem.model_fields.values()}
        sample = SpinMonitorItem.model_validate({aliases[k.lower()]: v for k, v in kwargs.items() if k.lower() in aliases}, strict=True)
        self.beam_id, self.s = beam_id, sample.s
        self.cmd_name, self.cmd_type = kwargs["name"], "SpinMonitor"
        self.interval = sample.sample_every_turns
        self.tags = np.array(sample.particle_ids, dtype=np.int64)
        folder = Path(sim.cfg.output_dir_particle) / "spin"
        name = _make_monitor_output_name(sim, beam_id, self.cmd_type, self.cmd_name, f"{self.s:.3f}")
        base = f"{sim.cfg.output_hms}_beam{beam_id}_{name}_s{self.s:.3f}"
        self._paths = folder / f"{base}_spin_bunch.csv", folder / f"{base}_spin_particles.csv"
        self._files = []
        self._writers = []

    def print(self):
        from logging import getLogger
        getLogger(__name__).info(f"S={self.s:.4f}, SpinMonitor {self.cmd_name}, sample every {self.interval} turn(s), "
                                 f"{len(self.tags)} requested particle IDs")

    def execute_cpu(self, sim):
        turn = sim.state.turn
        if turn % self.interval:
            return False
        if not self._writers:
            self._paths[0].parent.mkdir(parents=True, exist_ok=True)
            headers = (
                ("turn", "s_m", "bunch_harmonic_id", "live_macroparticles", "live_real_particles", "Sx_mean", "Sy_mean", "Ss_mean", "polarization",
                 "spin_norm_mean", "spin_norm_max_error", "reference_gamma", "anomaly_G"),
                ("turn", "s_m", "bunch_harmonic_id", "particle_id", "Sx", "Sy", "Ss", "gamma", "arrival_time_s"),
            )
            try:
                for path, header in zip(self._paths[:2 if len(self.tags) else 1], headers):
                    stream = path.open("x", encoding="utf-8", newline="")
                    self._files.append(stream)
                    writer = csv.writer(stream)
                    self._writers.append(writer)
                    writer.writerow(header)
            except BaseException:
                self.finalize(sim)
                raise

        beam = sim.beams[self.beam_id]
        p = beam.particles
        xp = p.xp
        initial_norm = np.linalg.norm(beam.spin_config.initial_spin)
        selected_ids = xp.asarray(self.tags) if len(self.tags) else None
        for bunch in beam.bunches:
            region = slice(bunch.start_idx, bunch.end_idx)
            ids = p.tag[region]
            spins = p.spin[region]
            live = ids > 0
            vectors = spins[live]
            count = len(vectors)
            # Within a PASS bunch every macro has the same physical weight.
            if count:
                if not xp.isfinite(vectors).all():
                    raise FloatingPointError("nonfinite spin in live particle at SpinMonitor")
                avg = vectors.mean(axis=0, dtype=np.float64)
                norms = xp.linalg.norm(vectors, axis=1)
                metrics = (*avg, xp.linalg.norm(avg), norms.mean(), xp.max(xp.abs(norms - initial_norm)))
                if xp is not np:
                    metrics = xp.asnumpy(xp.stack(metrics))
            else:
                metrics = (float("nan"), ) * 6
            key = turn, self.s, bunch.harmonic_id
            self._writers[0].writerow((*key, count, bunch.ratio * count, *metrics, bunch.gamma, beam.spin_anomaly))
            if count and selected_ids is not None:
                # Gather in pool order. The float64 spin columns represent every int32 tag exactly.
                keep = xp.flatnonzero(live & xp.isin(ids, selected_ids))
                if len(keep):
                    rows = xp.column_stack((ids[keep], spins[keep], p.dp[region][keep], p.z[region][keep]))
                    if xp is not np:
                        rows = xp.asnumpy(rows)
                    gamma = np.hypot(1., (bunch.p0 / bunch.m0) * (1. + rows[:, 4]))
                    t = bunch.t0 - rows[:, 5] / (bunch.beta * const.c)
                    for row, energy, time in zip(rows, gamma, t):
                        self._writers[1].writerow((*key, int(row[0]), *row[1:4], energy, time))
        for stream in self._files:
            stream.flush()

    def execute_gpu(self, sim):
        return self.execute_cpu(sim)

    def finalize(self, sim):
        for stream in self._files:
            stream.close()
        self._files.clear()
        self._writers.clear()
