"""ollama.residentModels in the Helm chart: every enabled model stays loaded, so the catalog must
fit in Ollama's memory limit (templates/catalog-validate.yaml). Runs `helm template`."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHART = ROOT / "charts" / "moe-router"
VIRTUALBOX = ROOT / "values" / "values-virtualbox.yaml"

pytestmark = pytest.mark.skipif(shutil.which("helm") is None, reason="needs helm")


def render(*args):
    return subprocess.run(["helm", "template", "moe", str(CHART), "--set", "router.hfToken.value=x", *args],
                          capture_output=True, text=True)


def env_value(manifest: str, name: str) -> str:
    lines = manifest.splitlines()
    i = next(i for i, line in enumerate(lines) if line.strip() == f"- name: {name}")
    return lines[i + 1].split("value:")[1].strip().strip('"')


def catalog(*models):
    """--set arguments for a catalog of (model_id, memory or None) on the chart's Ollama."""
    args = []
    for i, (model_id, memory) in enumerate(models):
        args += ["--set", f"catalog.models[{i}].model_id={model_id}", "--set", f"catalog.models[{i}].engine=ollama",
                 "--set", f"catalog.models[{i}].category=open-qa",
                 "--set", f"catalog.models[{i}].complexity_tier={'high' if i == 0 else 'low'}"]
        if i == 0:
            args += ["--set", "catalog.models[0].is_default=true"]
        if memory:
            args += ["--set", f"catalog.models[{i}].memory={memory}"]
    return args


RESIDENT = ["--set", "ollama.residentModels=true", "--set", "ollama.resources.limits.memory=8Gi",
            "--set", "ollama.reservedMemory=2Gi"]


def test_the_virtualbox_catalog_fits_and_stays_loaded():
    out = render("-f", str(VIRTUALBOX))
    assert out.returncode == 0, out.stderr
    assert env_value(out.stdout, "OLLAMA_KEEP_ALIVE") == "-1"
    assert env_value(out.stdout, "OLLAMA_MAX_LOADED_MODELS") == "6"      # 5 enabled models + bge-m3
    assert 'EMBEDDING_KEEP_ALIVE: "-1m"' in out.stdout


def test_models_that_fit_render():
    out = render(*RESIDENT, *catalog(("a:1b", "2Gi"), ("b:1b", "3.5Gi")))     # 2 + 3.5 + 2 reserved <= 8
    assert out.returncode == 0, out.stderr
    assert env_value(out.stdout, "OLLAMA_MAX_LOADED_MODELS") == "3"


def test_models_that_dont_fit_are_refused_with_the_sum():
    out = render(*RESIDENT, *catalog(("a:1b", "4Gi"), ("b:1b", "2560Mi")))    # 4 + 2.5 + 2 > 8
    assert out.returncode != 0
    assert "need 8704 MiB" in out.stderr and "a:1b 4Gi" in out.stderr and "disable a model" in out.stderr


def test_disabled_models_and_other_servers_dont_count():
    args = [*RESIDENT, *catalog(("a:1b", "4Gi"), ("b:1b", "100Gi"), ("c:1b", "100Gi")),
            "--set", "catalog.models[1].enabled=false",
            "--set", "catalog.models[2].inference_host=http://elsewhere:11434"]
    out = render(*args)
    assert out.returncode == 0, out.stderr
    assert env_value(out.stdout, "OLLAMA_MAX_LOADED_MODELS") == "2"      # a:1b + the embedding model


def test_a_resident_model_needs_its_memory():
    out = render(*RESIDENT, *catalog(("a:1b", "2Gi"), ("b:1b", None)))
    assert out.returncode != 0 and "catalog model b:1b: ollama.residentModels needs its memory" in out.stderr


def test_resident_models_need_a_memory_limit():
    out = render("--set", "ollama.residentModels=true", "--set", "ollama.resources.limits=null")
    assert out.returncode != 0 and "needs ollama.resources.limits.memory" in out.stderr


def test_memory_needs_a_unit():
    out = render(*RESIDENT, *catalog(("a:1b", "2GB")))
    assert out.returncode != 0 and "give it in Mi or Gi" in out.stderr


def test_off_by_default():
    out = render()
    assert out.returncode == 0, out.stderr
    assert env_value(out.stdout, "OLLAMA_KEEP_ALIVE") == "5m"
    assert "OLLAMA_MAX_LOADED_MODELS" not in out.stdout
