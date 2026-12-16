# This code is a Qiskit project.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Shot and job planning for reset-verified sampling campaigns (no network, no Qiskit Runtime).

Given the number of reference circuits, the target number of verified shots per circuit and a
pass fraction (fraction of shots whose ``cinit`` register is clean), the plan gives the raw shots,
the jobs (at most ``circuits_per_job`` circuits and ``max_shots_per_job`` raw shots each) and a
QPU-time estimate from a per-shot time (default 250 microseconds, an order of magnitude only:
use the ``usage`` of a finished job to calibrate it).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

DEFAULT_PASS_FRACTION = 0.89
DEFAULT_SECONDS_PER_SHOT = 250e-6
MAX_SHOTS_PER_JOB = 1_000_000


@dataclass(frozen=True)
class Unit:
    """Raw shots of one circuit inside a job."""

    circuit: str
    shots: int


@dataclass(frozen=True)
class Job:
    index: int
    units: tuple[Unit, ...]

    @property
    def shots(self) -> int:
        return sum(u.shots for u in self.units)


def raw_shots_for(useful_shots: int, pass_fraction: float) -> int:
    """Raw shots that leave ``useful_shots`` verified shots: ``ceil(useful / pass_fraction)``."""
    if not 0.0 < pass_fraction <= 1.0:
        raise ValueError(f"pass fraction must be in (0, 1], got {pass_fraction}")
    return math.ceil(useful_shots / pass_fraction)


def pack_jobs(circuits: list[str], shots_per_circuit: int, circuits_per_job: int = 3, max_shots_per_job: int = MAX_SHOTS_PER_JOB) -> list[Job]:
    """Pack circuits into jobs; a circuit that exceeds the job cap is split into chunks."""
    if circuits_per_job < 1:
        raise ValueError("circuits_per_job must be >= 1")
    pending = [Unit(c, shots_per_circuit) for c in circuits]
    jobs: list[Job] = []
    cur: list[Unit] = []
    total = 0
    for u in pending:
        left = u.shots
        while left > 0:
            room = max_shots_per_job - total
            if room <= 0 or len(cur) >= circuits_per_job:
                jobs.append(Job(len(jobs), tuple(cur)))
                cur, total = [], 0
                room = max_shots_per_job
            take = min(left, room)
            cur.append(Unit(u.circuit, take))
            total += take
            left -= take
    if cur:
        jobs.append(Job(len(jobs), tuple(cur)))
    return jobs


def plan_summary(circuits: list[str], useful_shots: int, pass_fraction: float = DEFAULT_PASS_FRACTION, circuits_per_job: int = 3,
                 max_shots_per_job: int = MAX_SHOTS_PER_JOB, seconds_per_shot: float = DEFAULT_SECONDS_PER_SHOT, controls: bool = False) -> dict:
    """Plan of a campaign: raw shots, jobs and estimated QPU time. ``controls`` adds one control circuit per circuit (same shots)."""
    raw = raw_shots_for(useful_shots, pass_fraction)
    names = list(circuits) + ([c + "_ctl" for c in circuits] if controls else [])
    jobs = pack_jobs(names, raw, circuits_per_job, max_shots_per_job)
    total = sum(j.shots for j in jobs)
    return {"circuits": len(names), "raw_shots_per_circuit": raw, "useful_shots_per_circuit": useful_shots, "jobs": len(jobs),
            "total_raw_shots": total, "qpu_seconds": total * seconds_per_shot, "pass_fraction": pass_fraction,
            "job_plan": [{"index": j.index, "shots": j.shots, "units": [asdict(u) for u in j.units]} for j in jobs]}


def main(argv: list[str] | None = None) -> int:
    """Command line: print the plan of a campaign (always a dry run: no hardware is contacted)."""
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Plan a reset-verified sampling campaign (dry run only).")
    ap.add_argument("--circuits", type=int, default=16, help="number of reference circuits")
    ap.add_argument("--useful-shots", type=int, default=200_000, help="verified shots wanted per circuit")
    ap.add_argument("--pass-fraction", type=float, default=DEFAULT_PASS_FRACTION)
    ap.add_argument("--circuits-per-job", type=int, default=3)
    ap.add_argument("--seconds-per-shot", type=float, default=DEFAULT_SECONDS_PER_SHOT)
    ap.add_argument("--controls", action="store_true", help="add a control circuit per circuit")
    ap.add_argument("--dry-run", action="store_true", default=True, help="accepted for clarity; this tool never submits")
    a = ap.parse_args(argv)
    s = plan_summary([f"ref{i:02d}" for i in range(a.circuits)], a.useful_shots, a.pass_fraction, a.circuits_per_job,
                     seconds_per_shot=a.seconds_per_shot, controls=a.controls)
    s.pop("job_plan")
    print(json.dumps(s, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
