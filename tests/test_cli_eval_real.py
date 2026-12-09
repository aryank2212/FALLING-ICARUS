import json

from skywatch.cli import main
from skywatch.models import AcousticEvent, Station


def test_eval_real_skips_events_from_unknown_nodes(tmp_path, capsys):
    """An event whose node is missing from stations.json gets no fusion result; eval-real must not crash."""
    (tmp_path / "stations.json").write_text(json.dumps([Station("n1", 52.0, 5.0).__dict__]))
    events = [AcousticEvent("n1-0001", "n1", 1_765_000_000.0, {"bird": 0.9, "jet": 0.1}, truth="noise:bird"),
              AcousticEvent("ghost-0001", "ghost", 1_765_000_100.0, {"bird": 0.9, "jet": 0.1}, truth="noise:bird")]
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(e.to_dict()) + "\n" for e in events))
    assert main(["eval-real", "--session", str(tmp_path)]) == 0
    out = capsys.readouterr()
    assert "1 labelled events have no fusion result" in out.err
    assert json.loads(out.out)["n_events"] == 1  # only the event that was actually fused is scored
