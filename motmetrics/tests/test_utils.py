# py-motmetrics - Metrics for multiple object tracker (MOT) benchmarking.
# https://github.com/cheind/py-motmetrics/
#
# MIT License
# Copyright (c) 2017-2020 Christoph Heindl, Jack Valmadre and others.
# See LICENSE file for terms.

"""Tests accumulation of events using utility functions."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import itertools

import numpy as np
import pandas as pd

import motmetrics as mm


def test_annotations_xor_predictions_present():
    """Tests frames that contain only annotations or predictions."""
    _ = None
    anno_tracks = {
        1: [0, 2, 4, 6, _, _, _],
        2: [_, _, 0, 2, 4, _, _],
    }
    pred_tracks = {
        1: [_, _, 3, 5, 7, 7, 7],
    }
    anno = _tracks_to_dataframe(anno_tracks)
    pred = _tracks_to_dataframe(pred_tracks)
    acc = mm.utils.compare_to_groundtruth(anno, pred, 'euclidean', distfields=['Position'], distth=2)
    mh = mm.metrics.create()
    metrics = mh.compute(acc, return_dataframe=False, metrics=[
        'num_objects', 'num_predictions', 'num_unique_objects',
    ])
    np.testing.assert_equal(metrics['num_objects'], 7)
    np.testing.assert_equal(metrics['num_predictions'], 5)
    np.testing.assert_equal(metrics['num_unique_objects'], 2)


def _tracks_to_dataframe(tracks):
    rows = []
    for track_id, track in tracks.items():
        for frame_id, position in zip(itertools.count(1), track):
            if position is None:
                continue
            rows.append({
                'FrameId': frame_id,
                'Id': track_id,
                'Position': position,
            })
    return pd.DataFrame(rows).set_index(['FrameId', 'Id'])


def _boxes(rows):
    """Build boxes with a common origin and height from (frame, id, width)."""
    return (pd.DataFrame(rows, columns=['FrameId', 'Id', 'Width'])
            .assign(X=0, Y=0, Height=4)
            .set_index(['FrameId', 'Id'])[['X', 'Y', 'Width', 'Height']])


def test_hota_single_zero_id():
    boxes = _boxes([(1, 0, 4)])
    acc = mm.utils.compare_to_groundtruth_reweighting(boxes, boxes)
    assert acc.mot_events['Type'].tolist() == ['MATCH']
    assert acc.mot_events[['OId', 'HId']].values.tolist() == [[0, 0]]


def test_hota_distinct_zero_and_max_ids():
    # The longer track should win both frames despite lower IoU in frame 1.
    # Using id - 1 as an index aliases 0 with the largest ID.
    gt = _boxes([(1, 7, 4), (2, 7, 4)])
    dt = _boxes([(1, 0, 3), (1, 19, 4), (2, 0, 4)])
    for left, right, column in [(gt, dt, 'HId'), (dt, gt, 'OId')]:
        acc = mm.utils.compare_to_groundtruth_reweighting(left, right)
        matches = acc.mot_events.loc[acc.mot_events.Type == 'MATCH', column]
        assert matches.tolist() == [0, 0]


def test_hota_counts_frames_with_only_one_side():
    # Track 1 is a perfect overlap but has two unmatched detections.
    # Track 2 has IoU 0.75 and better global alignment.
    gt = _boxes([(1, 1, 4)])
    dt = _boxes([(1, 1, 4), (1, 2, 3), (2, 1, 4), (3, 1, 4)])
    for left, right, column in [(gt, dt, 'HId'), (dt, gt, 'OId')]:
        acc = mm.utils.compare_to_groundtruth_reweighting(left, right)
        matches = acc.mot_events.loc[acc.mot_events.Type == 'MATCH', column]
        assert matches.tolist() == [2]
        result = mm.metrics.create().compute(acc, metrics=['hota_alpha'])
        np.testing.assert_allclose(result['hota_alpha'], [0.5])


def test_hota_sparse_ids_use_compact_alignment(monkeypatch):
    # Check the actual allocation dimensions without risking a large allocation
    # when running this test against an older implementation.
    gt = _boxes([(1, 100000, 4), (2, 7, 4)])
    dt = _boxes([(1, 900000, 4), (2, 900000, 4)])
    compute = mm.utils.compute_global_aligment_score

    def checked_alignment(frames, truth, tracker, num_gt_id, num_det_id, *args, **kwargs):
        assert (num_gt_id, num_det_id) == (2, 1)
        return compute(frames, truth, tracker, num_gt_id, num_det_id, *args, **kwargs)

    monkeypatch.setattr(mm.utils, 'compute_global_aligment_score', checked_alignment)
    acc = mm.utils.compare_to_groundtruth_reweighting(gt, dt)
    matches = acc.mot_events.loc[acc.mot_events.Type == 'MATCH']
    assert matches[['OId', 'HId']].values.tolist() == [[100000, 900000], [7, 900000]]


def test_hota_empty_sequence():
    boxes = _boxes([(1, 0, 4)])
    empty = boxes.iloc[:0]
    compare = mm.utils.compare_to_groundtruth_reweighting
    assert compare(empty, boxes).mot_events['Type'].tolist() == ['FP']
    assert compare(boxes, empty).mot_events['Type'].tolist() == ['MISS']
    assert compare(empty, empty).mot_events.empty


def test_global_alignment_preserves_one_based_callers():
    frames = {1: _boxes([(1, 2, 4)])}
    other = {1: _boxes([(1, 1, 4)])}
    alignment = mm.utils.compute_global_aligment_score(
        [1], frames, other, 2, 2, mm.distances.iou_matrix
    )
    np.testing.assert_array_equal(alignment, [[0, 0], [1, 0]])
