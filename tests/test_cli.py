from sectormomentum.cli import main


def test_run_prints_metrics(sample_path, capsys):
    code = main(["run", str(sample_path), "--lookback", "12", "--skip", "1", "--top", "3", "--cost-bps", "10"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Sharpe" in out and "Equal weight" in out and "NIFTY 50" in out


def test_grid_prints_table(sample_path, capsys):
    code = main(["grid", str(sample_path), "--lookbacks", "6,12", "--tops", "2,3", "--skips", "1"])
    out = capsys.readouterr().out
    assert code == 0
    assert "top2" in out and "L=12" in out and "out-of-sample" in out


def test_bad_path_returns_error(capsys):
    assert main(["run", "does/not/exist.csv"]) == 1
