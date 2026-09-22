from highlight import progress


def test_progress_tracks_phases_and_ignores_regressions():
    progress.begin("job-test-progress")
    progress.report("encode", percent=50, detail="分析画面")
    snap = progress.snapshot("job-test-progress")
    assert snap["phase"] == "encode"
    assert snap["percent"] >= 50
    assert snap["detail"] == "分析画面"
    progress.report("decode", percent=80)
    progress.report("encode", percent=60)
    later = progress.snapshot("job-test-progress")
    assert later["phase"] == "decode"
    assert later["percent"] >= 80
    progress.end(False, job_id="job-test-progress")
    done = progress.snapshot("job-test-progress")
    assert done["phase"] == "done"
    assert done["percent"] == 100


def test_progress_snapshot_missing_job():
    assert progress.snapshot("missing-job-xx") is None
    assert progress.snapshot(None) is None
