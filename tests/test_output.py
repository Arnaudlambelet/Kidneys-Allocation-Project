import numpy as np
from kidneysim.config import load_config
from kidneysim.setting import make_instance
from kidneysim.engine import simulate
from kidneysim.mechanisms import make_mechanism
from kidneysim.policies import make_policies
from kidneysim.output import make_tables, check_invariants


def tables_for(p, seed=0):
    inst = make_instance(p, seed)
    raw = simulate(p, inst, make_mechanism(p), make_policies(p), np.random.default_rng(seed))
    return make_tables(raw, inst, p), inst


def test_invariants_hold_for_both_fixed_rules():
    for rule in ["accept_all", "safe_only"]:
        p = load_config("configs/level0.yaml")
        p.policy = rule
        tables, inst = tables_for(p)
        check_invariants(tables, inst, p)


def test_tables_have_one_row_per_patient_and_kidney():
    p = load_config()
    tables, inst = tables_for(p)
    assert len(tables["patients"]) == len(inst.p_arrival)
    assert len(tables["kidneys"]) == len(inst.k_arrival)
    assert set(tables["patients"].outcome) <= {"transplanted", "exited", "censored"}


def test_save_result_writes_a_header_and_archives_the_previous_file(tmp_path, monkeypatch):
    from kidneysim.output import save_result, recorded_output
    monkeypatch.chdir(tmp_path)                          # results/ is created in a temporary folder
    with recorded_output() as out:
        print("first run")
    first = save_result("table", out.text(), script="demo")
    text = first.read_text()
    assert text.splitlines()[0].startswith("command: python ")
    assert [line.split(":")[0] for line in text.splitlines()[1:4]] == ["date", "commit", "uncommitted changes"]
    assert text.endswith("first run\n")
    second = save_result("table", "second run\n", script="demo")
    archived = list((tmp_path / "results" / "archive").glob("demo_table_*.txt"))
    print(f"\n  latest {second}, archived {[a.name for a in archived]}")
    assert second == first and second.read_text().endswith("second run\n")
    assert len(archived) == 1 and archived[0].read_text().endswith("first run\n")


def test_save_result_works_without_git(tmp_path, monkeypatch):
    import subprocess
    from kidneysim.output import save_result

    def no_git(*args, **kwargs):                         # what subprocess.run does when Git is not installed
        raise FileNotFoundError("git")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(subprocess, "run", no_git)
    lines = save_result("table", "a run\n", script="demo").read_text(encoding="utf-8").splitlines()
    print(f"\n  {lines[2]} | {lines[3]}")
    assert lines[2] == "commit: unknown" and lines[3] == "uncommitted changes: no"
    assert lines[-1] == "a run"
