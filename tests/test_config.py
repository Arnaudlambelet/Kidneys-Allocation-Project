from kidneysim.config import load_config


def test_base_loads():
    p = load_config()
    assert p.lambda_p == 500
    assert p.mechanism == "fcfs"


def test_level0_changes_types_and_keeps_defaults():
    p = load_config("configs/level0.yaml")
    assert [t.name for t in p.patient_types] == ["healthy", "unhealthy"]
    assert p.expiry_rounds == 230
