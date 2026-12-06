#!/usr/bin/env python3
"""
check_machine.py - one-time check of a new run machine (called by setup_1060.bat).

Checks that the Python packages import, that PyTorch sees the GPU, that a small float64
training step with second derivatives runs on it, that a full GPU memory gives a clean
out-of-memory error (instead of the driver spilling into system RAM, which would make an
oversized run crawl for days), and that git can commit (identity) and push (sign-in).
Ends with "All checks passed" or a list of what to fix.
"""
from __future__ import annotations

import importlib
import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
problems: list[str] = []


def step(msg: str) -> None:
    print(f"\n== {msg}")


def report() -> int:
    print()
    if problems:
        print("PROBLEMS - fix these, then run setup_1060.bat again:")
        for p in problems:
            print(f" - {p}")
        return 1
    print("All checks passed. Start the batch with:  run_1060.bat")
    return 0


def main() -> int:
    step("Python packages")
    for name in ("numpy", "scipy", "matplotlib", "tqdm", "torch"):
        try:
            mod = importlib.import_module(name)
            print(f"   {name} {getattr(mod, '__version__', '')}")
        except Exception as e:
            problems.append(f"the Python package {name} does not import ({e})")
    try:
        import torch
    except Exception:
        return report()

    step("PyTorch and the GPU")
    print(f"   PyTorch {torch.__version__}, built for CUDA {torch.version.cuda}")
    if not torch.cuda.is_available():
        problems.append("PyTorch does not see the GPU: update the NVIDIA driver")
        return report()
    dev = torch.device("cuda:0")
    major, minor = torch.cuda.get_device_capability(0)
    free, total = torch.cuda.mem_get_info(0)
    print(f"   {torch.cuda.get_device_name(0)}, compute capability {major}.{minor}, "
          f"{total / 2**30:.2f} GB, {free / 2**30:.2f} GB free")

    step("float64 training step with second derivatives on the GPU")
    try:
        x = torch.linspace(0, 1, 100_000, dtype=torch.float64, device=dev).reshape(-1, 1)
        x.requires_grad_(True)
        net = torch.nn.Sequential(torch.nn.Linear(1, 32), torch.nn.Tanh(), torch.nn.Linear(32, 32),
                                  torch.nn.Tanh(), torch.nn.Linear(32, 1)).to(device=dev, dtype=torch.float64)
        y = net(x)
        dy = torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]
        d2y = torch.autograd.grad(dy, x, torch.ones_like(dy), create_graph=True)[0]
        (d2y ** 2).mean().backward()
        torch.cuda.synchronize()
        print("   ok")
    except Exception as e:
        problems.append(f"the GPU test step failed: {e}")

    step("Full GPU memory: clean out-of-memory error, no spill into system RAM")
    blocks: list = []
    spills = None
    chunk = 256 * 2**20
    try:
        while len(blocks) * chunk < total + 2**30:
            blocks.append(torch.empty(chunk, dtype=torch.uint8, device=dev))
        spills = True
    except RuntimeError as e:                      # torch.cuda.OutOfMemoryError is a RuntimeError
        if "out of memory" in str(e).lower():
            spills = False
        else:
            print(f"   unexpected error: {e}")
    finally:
        n_blocks = len(blocks)
        blocks.clear()
        torch.cuda.empty_cache()
    if spills:
        problems.append(
            "the NVIDIA driver spills into system RAM when the GPU memory is full, so a run that does not "
            "fit would crawl instead of failing. Set: NVIDIA Control Panel > Manage 3D settings > "
            "CUDA - Sysmem Fallback Policy > Prefer No Sysmem Fallback > Apply")
    elif spills is False:
        print(f"   ok (out-of-memory error after {n_blocks * 256} MiB)")

    step("git")
    try:
        def g(*a):
            return subprocess.run(["git", *a], cwd=str(REPO), capture_output=True, text=True)

        email = g("config", "user.email").stdout.strip()
        if email:
            print(f"   commits are made as {g('config', 'user.name').stdout.strip()} <{email}>")
        else:
            an = g("log", "-1", "--format=%an").stdout.strip()
            ae = g("log", "-1", "--format=%ae").stdout.strip()
            if an and ae:
                g("config", "user.name", an)
                g("config", "user.email", ae)
                print(f"   commits from this clone are made as {an} <{ae}> (taken from the last commit)")
            else:
                problems.append('git has no identity: git config user.name "Your Name" and '
                                'git config user.email "you@example.com"')
        print("   testing push access (a GitHub sign-in window may open once) ...")
        if subprocess.run(["git", "push", "--dry-run"], cwd=str(REPO)).returncode == 0:
            print("   push access: ok")
        else:
            problems.append("git cannot push to GitHub: sign in when the window opens")
    except FileNotFoundError:
        problems.append("git is not installed or not on PATH: install Git for Windows")
    return report()


if __name__ == "__main__":
    sys.exit(main())
