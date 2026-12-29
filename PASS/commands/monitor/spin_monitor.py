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
        initial_norm = np.linalg.norm(beam.spin_config.initial_spin)
        host = np.asarray if p.xp is np else p.xp.asnumpy
        for bunch in beam.bunches:
            region = slice(bunch.start_idx, bunch.end_idx)
            ids = host(p.tag[region])
            spins = host(p.spin[region])
            live = ids > 0
            vectors = spins[live]
            count = len(vectors)
            # Within a PASS bunch every macro has the same physical weight.
            if count:
                if not np.isfinite(vectors).all():
                    raise FloatingPointError("nonfinite spin in live particle at SpinMonitor")
                avg = vectors.mean(axis=0, dtype=np.float64)
                deviation = np.linalg.norm(vectors, axis=1)
                metrics = (*avg, np.linalg.norm(avg), deviation.mean(), np.max(np.abs(deviation - initial_norm)))
            else:
                metrics = (float("nan"), ) * 6
            key = turn, self.s, bunch.harmonic_id
            self._writers[0].writerow((*key, count, bunch.ratio * count, *metrics, bunch.gamma, beam.spin_anomaly))
            if len(self.tags):
                keep = live & np.isin(ids, self.tags)
                bg = (bunch.p0 / bunch.m0) * (1. + host(p.dp[region])[keep].astype(np.float64))
                gamma = np.hypot(1., bg)
                t = bunch.t0 - host(p.z[region])[keep].astype(np.float64) / (bunch.beta * const.c)
                for pid, spin, energy, time in zip(ids[keep], spins[keep], gamma, t):
                    self._writers[1].writerow((*key, pid, *spin, energy, time))
        for stream in self._files:
            stream.flush()

    def execute_gpu(self, sim):
        return self.execute_cpu(sim)

    def finalize(self, sim):
        for stream in self._files:
            stream.close()
        self._files.clear()
        self._writers.clear()
