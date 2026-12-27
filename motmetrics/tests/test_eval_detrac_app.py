# py-motmetrics - Metrics for multiple object tracker (MOT) benchmarking.
# https://github.com/cheind/py-motmetrics/
#
# MIT License
# Copyright (c) 2017-2020 Christoph Heindl, Jack Valmadre and others.
# See LICENSE file for terms.

"""Tests for the DETRAC command-line evaluator."""

import shutil
import sys
from pathlib import Path

import pytest

from motmetrics.apps import eval_detrac


@pytest.mark.parametrize("args", [[], ["--loglevel", "DeBuG"]])
def test_eval_detrac_log_level(args, tmp_path, monkeypatch, capsys):
    gt = tmp_path / "gt"
    gt.mkdir()
    shutil.copy(Path(__file__).parents[1] / "data" / "iotest" / "detrac.xml", gt)
    results = tmp_path / "results"
    results.mkdir()
    (results / "detrac.txt").write_text("1,1,745.6,357.33,148.2,115.14,1,-1,-1,-1\n")
    monkeypatch.setattr(sys, "argv", ["eval_detrac", str(gt), str(results), *args])

    eval_detrac.main()

    output = capsys.readouterr().out
    assert "detrac" in output
    assert "OVERALL" in output


@pytest.mark.parametrize("level", ["invalid", "20"])
def test_eval_detrac_rejects_invalid_log_level(level, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["eval_detrac", "gt", "results", "--loglevel", level])
    with pytest.raises(ValueError, match="Invalid log level"):
        eval_detrac.main()
