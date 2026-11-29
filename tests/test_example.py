from examples.run_sample import main


def test_example_runs(capsys):
    main()
    out = capsys.readouterr().out
    assert "손익분기" in out and "KTB10Y" in out
