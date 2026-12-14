import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "env_report.py"


def load():
    spec = importlib.util.spec_from_file_location("env_report", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pkg_versions_has_core_packages():
    v = load().pkg_versions()
    assert v["torch"] is not None
    assert v["transformers"] is not None
    assert v["peft"] is not None


def test_gpu_info_has_cuda_flag():
    info = load().gpu_info()
    assert isinstance(info["cuda_available"], bool)
