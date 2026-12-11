"""OptiTrack Motive CSV parsing."""

from __future__ import annotations

import numpy as np
import pytest

from foundational_set.motion import parse_motive_csv, save_motion


def _write_motive(path, n=5, hz=120.0):
    header = ["Format Version", "1.23", "Take Name", "t", "Capture Frame Rate",
              str(hz), "Export Frame Rate", str(hz), "Coordinate Space",
              "Global", "Length Units", "Millimeters"]
    type_row = ["", "Type", "Rigid Body", "Rigid Body", "Rigid Body",
                "Rigid Body", "Rigid Body", "Rigid Body", "Rigid Body",
                "Rigid Body Marker", "Rigid Body Marker", "Rigid Body Marker"]
    name_row = ["", "Name", "Head", "Head", "Head", "Head", "Head", "Head",
                "Head", "Head:Marker1", "Head:Marker1", "Head:Marker1"]
    id_row = [""] * 12
    prop_row = ["", "", "Rotation", "Rotation", "Rotation", "Position",
                "Position", "Position", "", "Position", "Position",
                "Position"]
    lab_row = ["Frame", "Time (Seconds)", "X", "Y", "Z", "X", "Y", "Z", "",
               "X", "Y", "Z"]
    lines = [",".join(header), ",".join(type_row), ",".join(name_row),
             ",".join(id_row), ",".join(prop_row), ",".join(lab_row)]
    for i in range(n):
        vals = [str(i), f"{i/hz:.6f}", "1", "2", "3", "100", "200", "300",
                "0.5", "1", "2", "3"]
        lines.append(",".join(vals))
    path.write_text("\n".join(lines) + "\n")


def test_parse_motive(tmp_path):
    p = tmp_path / "run_eul_world.csv"
    _write_motive(p)
    m = parse_motive_csv(p)
    assert m["rigid_body"] == "Head"
    assert m["frame_rate_hz"] == 120.0
    assert m["time_s"].shape == (5,)
    assert m["position_mm"].shape == (5, 3)
    assert m["position_mm"][0].tolist() == [100, 200, 300]
    assert m["rotation_xyz_deg"][0].tolist() == [1, 2, 3]


def test_save_motion(tmp_path):
    p = tmp_path / "m.csv"
    _write_motive(p)
    m = parse_motive_csv(p)
    out = tmp_path / "motion.npz"
    save_motion(out, m)
    z = np.load(out)
    assert z["position_mm"].shape == (5, 3)
    assert "meta" in z
