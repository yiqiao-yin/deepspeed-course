"""Offline checks for the ZeRO-3 launcher. GPU commands are replaced with stubs."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


LauncherFixture = tuple[Path, dict[str, str], Path]


LAB = Path(__file__).resolve().parent
DEFAULT_MODEL = "Qwen/Qwen3-4B"
CONTROL_MODEL = "Qwen/Qwen3-0.6B"


@pytest.fixture
def launcher(tmp_path: Path) -> LauncherFixture:
    lab = tmp_path / "lab"
    lab.mkdir()
    for name in ("run_deepspeed.sh", "measure_zero3.py", "ds_config_bf16.json", "ds_config_nf4.json"):
        shutil.copy2(LAB / name, lab)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python3").symlink_to(sys.executable)
    trace = tmp_path / "commands.jsonl"
    for name in ("nvidia-smi", "uv"):
        stub = bin_dir / name
        stub.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "with open(os.environ['LAUNCH_TRACE'], 'a', encoding='utf-8') as file:\n"
            "    print(json.dumps([os.path.basename(sys.argv[0]), *sys.argv[1:]]), file=file)\n",
            encoding="utf-8",
        )
        stub.chmod(0o755)

    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "LAUNCH_TRACE": str(trace)}
    env.pop("SLURM_SUBMIT_DIR", None)
    env.pop("ALLOW_CPU", None)
    return lab, env, trace


@pytest.mark.parametrize("args, arm", [(("--plan",), "bf16"), (("bf16", "--plan"), "bf16"),
                                      (("--plan", "nf4"), "nf4")])
def test_plan_runs_before_gpu_checks(launcher: LauncherFixture, args: tuple[str, ...], arm: str) -> None:
    lab, env, trace = launcher
    result = subprocess.run([lab / "run_deepspeed.sh", *args], env=env,
                            cwd=lab.parent, capture_output=True, text=True, check=True)
    assert f"Arm: {arm}" in result.stdout
    assert f"Model: {DEFAULT_MODEL}" in result.stdout
    assert "GPU measurements: NOT PERFORMED" in result.stdout
    assert not trace.exists()
    assert not (lab / "results").exists()


def test_allow_cpu_only_runs_the_plan(launcher: LauncherFixture) -> None:
    lab, env, trace = launcher
    env["ALLOW_CPU"] = "1"
    for command in ([lab / "run_deepspeed.sh", "nf4"],
                    [sys.executable, "-S", lab / "measure_zero3.py", "--arm", "nf4"]):
        result = subprocess.run(command, env=env, cwd=lab, capture_output=True,
                                text=True, check=True)
        assert "Arm: nf4" in result.stdout
        assert "GPU measurements: NOT PERFORMED" in result.stdout
    assert not trace.exists()
    assert not (lab / "results").exists()


def test_missing_torch_reports_gpu_requirement(launcher: LauncherFixture) -> None:
    lab, env, _ = launcher
    result = subprocess.run([sys.executable, "-S", lab / "measure_zero3.py", "--arm", "bf16"],
                            env=env, cwd=lab, capture_output=True, text=True)
    assert result.returncode == 1
    assert "needs CUDA and PyTorch on two GPUs" in result.stderr
    assert "Traceback" not in result.stderr
    assert not (lab / "results").exists()


@pytest.mark.parametrize("args, message", [
    (("nf4", "--max-steps", "1"), "Unsupported argument: --max-steps"),
    (("fp16",), "Unsupported argument: fp16"),
    (("bf16", "nf4"), "Choose one arm"),
    (("--plan", "--plan"), "Specify --plan only once"),
    (("--model",), "--model requires a checkpoint identifier"),
    (("--model", "--plan"), "--model requires a checkpoint identifier"),
    (("--model", ""), "--model requires a checkpoint identifier"),
    (("--model", CONTROL_MODEL, "--model", DEFAULT_MODEL), "Specify --model only once"),
    (("--model", "unknown/checkpoint"), "invalid choice"),
])
def test_rejects_ambiguous_or_unsupported_arguments(launcher: LauncherFixture, args: tuple[str, ...], message: str) -> None:
    lab, env, trace = launcher
    result = subprocess.run(["bash", lab / "run_deepspeed.sh", *args], env=env,
                            capture_output=True, text=True)
    assert result.returncode == 2
    assert message in result.stderr
    assert not trace.exists()


@pytest.mark.parametrize("args, arm", [((), "bf16"), (("bf16",), "bf16"), (("nf4",), "nf4")])
@pytest.mark.parametrize("model", [None, CONTROL_MODEL])
def test_gpu_launch_arguments(launcher: LauncherFixture, args: tuple[str, ...], arm: str, model: str | None) -> None:
    lab, env, trace = launcher
    model_args = ["--model", model] if model else []
    subprocess.run(["bash", lab / "run_deepspeed.sh", *args, *model_args], env=env, cwd=lab.parent,
                   capture_output=True, text=True, check=True)
    assert [json.loads(line) for line in trace.read_text().splitlines()] == [
        ["nvidia-smi"],
        ["uv", "run", "--locked", "deepspeed", "--num_gpus=2", "measure_zero3.py",
         "--arm", arm, *model_args, "--output-dir", f"results/{arm}"],
    ]


def test_spooled_slurm_script_uses_submission_directory(launcher: LauncherFixture) -> None:
    lab, env, trace = launcher
    spool_script = shutil.copy2(lab / "run_deepspeed.sh", lab.parent / "slurm_script")
    subprocess.run(
        ["bash", spool_script, "nf4"], env={**env, "SLURM_SUBMIT_DIR": str(lab)},
        cwd=lab.parent, capture_output=True, text=True, check=True,
    )
    assert json.loads(trace.read_text().splitlines()[-1])[-4:] == [
        "--arm", "nf4", "--output-dir", "results/nf4",
    ]


@pytest.mark.parametrize("arm", ["bf16", "nf4"])
@pytest.mark.parametrize("via_launcher", [False, True])
def test_control_model_plan(launcher: LauncherFixture, arm: str, via_launcher: bool) -> None:
    lab, env, trace = launcher
    env["PYTHONPROFILEIMPORTTIME"] = "1"
    command = [lab / "run_deepspeed.sh", arm] if via_launcher else [
        sys.executable, lab / "measure_zero3.py", "--arm", arm,
    ]
    result = subprocess.run(
        [*command, "--plan", "--model", CONTROL_MODEL], env=env,
        cwd=lab.parent, capture_output=True, text=True, check=True,
    )
    assert f"Model: {CONTROL_MODEL}" in result.stdout
    assert f"Arm: {arm}" in result.stdout
    assert "GPU measurements: NOT PERFORMED" in result.stdout
    assert "import time:" in result.stderr
    assert not {"torch", "transformers", "deepspeed"} & {
        line.rsplit("|", 1)[-1].strip() for line in result.stderr.splitlines()
    }
    assert not trace.exists()
    assert not (lab / "results").exists()


@pytest.mark.parametrize("model_args, message", [
    (["--model"], "expected one argument"),
    (["--model", "unknown/checkpoint"], "invalid choice"),
    (["--model", CONTROL_MODEL, "--model", DEFAULT_MODEL], "Specify --model only once"),
])
def test_entry_point_rejects_invalid_model_selection(model_args: list[str], message: str) -> None:
    result = subprocess.run(
        [sys.executable, LAB / "measure_zero3.py", "--arm", "bf16", *model_args],
        capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert message in result.stderr
