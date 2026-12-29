"""Aggregate independent and interleaved role costs without touching any prior raw record."""

from pathlib import Path
import hashlib, json

D = Path(__file__).resolve().parent
root = D / "duplex"


def read(p):
    return json.loads(p.read_bytes())


def measure(data):
    return dict(
        wall=data["total"]["wall_seconds"],
        cpu=data["total"]["cpu_seconds"],
        peak=data["total"]["peak_wall"],
        post=data["post"]["wall_seconds"],
        post_peak=data["post"]["peak_wall"],
    )


def main():
    out = {
        "components": {
            n: hashlib.sha256((D / n).read_bytes()).hexdigest()
            for n in (
                "duplex25.py",
                "carriage25.py",
                "express25.py",
                "rapid25.py",
                "lifetime25.py",
                "lazy25.py",
            )
        },
        "rows": [],
    }
    count = 0
    for j, p in ((27, "luna"), (66, "pilot")):
        duo = read(root / f"{j}-{p}-01.json")
        a = read(D / "scope-17" / "expense" / f"{j}-0-{p}-carriage25-16-1.json")[
            "summary"
        ]
        b = read(root / f"{j}-{p}-1.json")
        assert sorted(duo["checks"]) == ["0", "1"] and len(duo["groups"]) == 2
        for seq, group in enumerate(duo["groups"]):
            one = a if seq == 0 else b["groups"][0]
            assert group["role"] == seq
            assert group["trace"] == one["trace"] and group["scores"] == one["scores"]
            assert group["start_mismatch"] == one["start_mismatch"]
            peak = (a["memory_MiB"] if seq == 0 else b["final"])["peak_commit"]
            row = dict(
                j=j,
                peer=p,
                role=seq,
                trace=group["trace"],
                orders=sum(group["scores"]),
                release=group["release"],
                single=measure(one),
                interleaved=measure(group),
                single_mib=peak,
                duo_mib=duo["final"]["peak_commit"],
                total_cpu=duo["cpu"],
            )
            assert peak < 900 and duo["final"]["peak_commit"] < 1200
            print(
                j,
                p,
                seq,
                sum(group["scores"]),
                row["single"],
                row["interleaved"],
                peak,
                duo["final"]["peak_commit"],
                flush=True,
            )
            count += 400 * 16
            out["rows"].append(row)
    out["pairs"] = count
    (root / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
