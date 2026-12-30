"""Launch the RANGER RGB-D policy server."""
import argparse
import hashlib
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WEIGHT_SHA = "5a6730bf8f9b3467d5978be332b3551e17c9bc05865f659572f1313322abd2fd"
SELECTOR_SHA = "eb926f05a042e495872c41e23922977b54b49fb87c480e6782b527caeddcec69"


def verify_file(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise SystemExit(f"SHA256 mismatch: {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--port", type=int, default=9052)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    verify_file(a.checkpoint, WEIGHT_SHA)
    selector = HERE / "selector.yaml"
    verify_file(selector, SELECTOR_SHA)
    snapshot = HERE / "vendor/ranger_runtime"
    policy_core = HERE / "vendor/policy_core"
    server = snapshot / "CrowdSim/tools/navdp_modeless_server.py"
    for path in (server, policy_core / "baselines/flux/policy_network.py"):
        if not path.is_file():
            raise SystemExit(f"Missing bundled source: {path}")
    if a.check:
        print("RANGER checkpoint and selector verified.")
        return
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    os.execve(sys.executable, [
        sys.executable, "-u", str(server), "--checkpoint", str(a.checkpoint.resolve()),
        "--flux-root", str(policy_core), "--selector-config", str(selector),
        "--algorithm", "ranger",
        "--device", a.device, "--port", str(a.port), "--candidates", "16",
        "--flow-steps", "5",
    ], env)


if __name__ == "__main__":
    main()
