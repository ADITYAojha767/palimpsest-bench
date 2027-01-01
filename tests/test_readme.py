from pathlib import Path


README = Path(__file__).parents[1] / "README.md"


def test_readme_states_gate_posture_and_detector_caveat():
    readme = README.read_text()

    assert "`promote_hybrid_ab=False`" in readme
    assert "scores <= 55.0% do not rule out internal or late-layer leakage" in readme
