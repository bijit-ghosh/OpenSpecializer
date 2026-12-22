"""``openspecializer`` command-line interface."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from openspecializer import __version__
from openspecializer.core.config import load_config
from openspecializer.core.errors import OpenSpecializerError
from openspecializer.core.signing import KEY_ENV, SigningKey, VerifyingKey


def _key(args: argparse.Namespace) -> SigningKey:
    if getattr(args, "ephemeral_key", False):
        print("WARNING: using an ephemeral auditor key (dev only)", file=sys.stderr)
        return SigningKey.generate_ephemeral()
    if getattr(args, "key", None):
        return SigningKey.from_pem_file(args.key)
    return SigningKey.from_env()


def cmd_keygen(args: argparse.Namespace) -> int:
    key = SigningKey.generate_ephemeral()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(key.to_pem())
    print(
        json.dumps(
            {
                "private_key": str(out),
                "key_id": key.key_id,
                "public_key_hex": key.verifying_key.to_bytes().hex(),
            }
        )
    )
    return 0


def cmd_synth(args: argparse.Namespace) -> int:
    from openspecializer.synthetic import write

    d, g = write(args.out, n=args.n, seed=args.seed)
    print(json.dumps({"dataset": str(d), "golden": str(g)}))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from openspecializer.engine import Engine

    cfg = load_config(args.config)
    champion = None
    if args.registry:
        from openspecializer.registry import Registry, registry_key

        champion = Registry(args.registry).champion(registry_key(cfg))
    with Engine(
        cfg, args.workdir, auditor_key=_key(args), base_dir=args.base_dir, champion=champion
    ) as engine:
        res = engine.run(max_steps=args.max_steps)
    print(
        json.dumps(
            {
                "run_id": res.run_id,
                "final_state": res.final_state.value,
                "promoted": res.promoted,
                "head_hash": res.head_hash,
                "blocked_by": res.blocked_by,
                "awaiting_approval": res.awaiting_approval,
                "approval_request": str(res.approval_request) if res.approval_request else None,
                "run_dir": str(engine.workdir),
            },
            indent=2,
        )
    )
    if res.awaiting_approval:
        return 5
    return {"COMPLETED": 0, "ROLLED_BACK": 2, "FAILED": 3}.get(res.final_state.value, 0)


def cmd_approve(args: argparse.Namespace) -> int:
    from openspecializer.governance import read_request, sign_approval, submit

    req = read_request(args.run_dir)
    key = SigningKey.from_pem_file(args.key)
    if key.verifying_key.to_bytes().hex() not in req["approvers"]:
        print("error: this key is not an authorised approver for the run", file=sys.stderr)
        return 1
    approval = sign_approval(
        key,
        run_id=req["run_id"],
        subject=req["subject"],
        decision="reject" if args.reject else "approve",
        comment=args.comment,
    )
    path = submit(args.run_dir, approval)
    print(
        json.dumps(
            {
                "approval_id": approval.approval_id,
                "decision": approval.body.decision,
                "run_id": approval.body.run_id,
                "subject": approval.body.subject,
                "file": str(path),
            }
        )
    )
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from openspecializer.report import build_report, render_json, render_markdown

    rep = build_report(args.run_dir)
    text = render_json(rep) if args.format == "json" else render_markdown(rep)
    if args.out:
        Path(args.out).write_text(text)
        print(json.dumps({"report": args.out}))
    else:
        sys.stdout.write(text)
    return 0


def _pinned_pubkey(args: argparse.Namespace) -> VerifyingKey:
    if args.auditor_pubkey:
        return VerifyingKey.from_bytes(bytes.fromhex(args.auditor_pubkey))
    return _key(args).verifying_key


def cmd_registry(args: argparse.Namespace) -> int:
    from openspecializer.registry import Registry

    reg = Registry(args.registry)
    if args.action == "register":
        e = reg.register(args.target, _pinned_pubkey(args))
        print(json.dumps({"seq": e.seq, "key": e.key, "variant_id": e.variant_id, "run_id": e.run_id}))
    elif args.action == "rollback":
        e = reg.rollback(args.target, args.reason or "")
        print(json.dumps({"seq": e.seq, "key": e.key, "restored_variant_id": e.variant_id}))
    elif args.action == "show":
        keys = [args.target] if args.target else reg.keys()
        out = {}
        for k in keys:
            cur = reg.current(k)
            out[k] = (
                None if cur is None else {"variant_id": cur.variant_id, "run_id": cur.run_id, "seq": cur.seq}
            )
        print(json.dumps(out, indent=2))
    elif args.action == "history":
        print(
            json.dumps(
                [e.model_dump(mode="json", exclude={"variant"}) for e in reg.history(args.target)], indent=2
            )
        )
    else:  # verify
        reg.verify()
        print(json.dumps({"ok": True, "entries": len(reg.entries)}))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    from openspecializer.core.signing import VerifyingKey
    from openspecializer.verify import dump, verify_run_dir

    vk = VerifyingKey.from_bytes(bytes.fromhex(args.pubkey)) if args.pubkey else None
    rep = verify_run_dir(args.run_dir, vk)
    print(dump(rep))
    return 0 if rep.ok else 3


def cmd_replay(args: argparse.Namespace) -> int:
    from openspecializer.verify import replay

    ok, original, replayed = replay(args.run_dir, _key(args), base_dir=args.base_dir)
    print(json.dumps({"reproducible": ok, "original_head": original, "replay_head": replayed}, indent=2))
    return 0 if ok else 4


def cmd_readiness(args: argparse.Namespace) -> int:
    from openspecializer.readiness import main as readiness_main

    return readiness_main(json_out=args.json)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="openspecializer", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    k = sub.add_parser("keygen", help="generate an Ed25519 auditor key (PEM, 0600)")
    k.add_argument("--out", required=True)
    k.set_defaults(fn=cmd_keygen)

    s = sub.add_parser("synth", help="write the synthetic demo dataset")
    s.add_argument("--out", default="examples/data")
    s.add_argument("--n", type=int, default=900)
    s.add_argument("--seed", type=int, default=7)
    s.set_defaults(fn=cmd_synth)

    def keyopts(sp: argparse.ArgumentParser) -> None:
        g = sp.add_mutually_exclusive_group()
        g.add_argument("--key", help=f"auditor private key PEM (default: ${KEY_ENV})")
        g.add_argument("--ephemeral-key", action="store_true", help="dev only: throwaway auditor key")
        sp.add_argument("--base-dir", default=".", help="base for relative dataset paths")

    r = sub.add_parser("run", help="execute a specialization run")
    r.add_argument("--config", required=True)
    r.add_argument("--workdir", default="runs")
    r.add_argument("--max-steps", type=int, default=None, help="stop after N stages (checkpoint)")
    r.add_argument("--registry", help="champion registry: specialise against its current champion")
    keyopts(r)
    r.set_defaults(fn=cmd_run)

    v = sub.add_parser("verify", help="verify a run directory's log, verdicts and artifacts")
    v.add_argument("run_dir")
    v.add_argument("--pubkey", help="trusted auditor public key (hex); default: key stored in run dir")
    v.set_defaults(fn=cmd_verify)

    rp = sub.add_parser("replay", help="re-execute a run and check bit-for-bit reproducibility")
    rp.add_argument("run_dir")
    keyopts(rp)
    rp.set_defaults(fn=cmd_replay)

    ap = sub.add_parser("approve", help="sign a human approval (or --reject veto) for a paused run")
    ap.add_argument("run_dir")
    ap.add_argument("--key", required=True, help="approver Ed25519 private key PEM")
    ap.add_argument("--reject", action="store_true", help="veto the promotion")
    ap.add_argument("--comment", default="")
    ap.set_defaults(fn=cmd_approve)

    rep = sub.add_parser("report", help="model card / run report from verified evidence")
    rep.add_argument("run_dir")
    rep.add_argument("--format", choices=("md", "json"), default="md")
    rep.add_argument("--out", help="write to file instead of stdout")
    rep.set_defaults(fn=cmd_report)

    rg = sub.add_parser("registry", help="champion registry (continuous specialization)")
    rg.add_argument("action", choices=("register", "show", "history", "rollback", "verify"))
    rg.add_argument("target", nargs="?", default="", help="run dir (register) or registry key")
    rg.add_argument("--registry", default="registry.jsonl")
    rg.add_argument("--reason", help="required for rollback")
    rg.add_argument("--auditor-pubkey", help="pinned auditor public key (hex) for register")
    keyopts(rg)
    rg.set_defaults(fn=cmd_registry)

    rd = sub.add_parser("readiness", help="production-readiness scorecard")
    rd.add_argument("--json", action="store_true")
    rd.set_defaults(fn=cmd_readiness)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        rc: int = args.fn(args)
    except OpenSpecializerError as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return rc


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
