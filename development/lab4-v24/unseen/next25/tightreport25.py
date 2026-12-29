"""Check the alternate exact solver on both frozen 16-lane references and exhaustive tests."""

from pathlib import Path
import json, hashlib
from duplexreport25 import measure

D = Path(__file__).resolve().parent
root = D / "compact"


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    base = read(D / "duplex" / "summary.json")
    checks = {}
    for name in ("express25", "rapid25"):
        prev = read(D / f"checks-{name}-0_48.json")
        now = read(root / f"checks-{name}-0_48.json")
        assert digest(root / f"{name}.py") == now["sha256"]
        assert prev["totals"] == now["totals"] and prev["details"] == now["details"]
        checks[name] = dict(sha256=now["sha256"], counts=now["totals"])
    pairs = []
    total = 0
    for old in base["rows"]:
        j, peer, role = old["j"], old["peer"], old["role"]
        solo = read(root / "duplex" / f"{j}-{peer}-{role}.json")
        both = read(root / "duplex" / f"{j}-{peer}-01.json")
        assert solo["verified"] and both["verified"]
        a = solo["groups"][0]
        b = both["groups"][role]
        assert a["role"] == b["role"] == role
        assert a["trace"] == b["trace"] == old["trace"]
        assert a["scores"] == b["scores"] and sum(a["scores"]) == old["orders"]
        assert a["start_mismatch"] == b["start_mismatch"]
        assert a["release"] == b["release"] == old["release"]
        peak0 = solo["final"]["peak_commit"]
        peak1 = both["final"]["peak_commit"]
        assert peak0 < 900 and peak1 < 1200
        pair = dict(
            j=j,
            peer=peer,
            role=role,
            orders=old["orders"],
            trace=old["trace"],
            release=old["release"],
            single=dict(
                before=old["single"],
                after=measure(a),
                first_mib=old["single_mib"],
                last_mib=peak0,
            ),
            interleaved=dict(
                before=old["interleaved"],
                after=measure(b),
                first_mib=old["duo_mib"],
                last_mib=peak1,
            ),
        )
        pairs.append(pair)
        print(
            j,
            peer,
            role,
            old["single"]["wall"],
            pair["single"]["after"]["wall"],
            old["interleaved"]["wall"],
            pair["interleaved"]["after"]["wall"],
            peak0,
            peak1,
            flush=True,
        )
        total += 2 * 16 * 400
    (root / "summary.json").write_text(
        json.dumps(dict(verified_pairs=total, modules=checks, pairs=pairs), indent=1),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
