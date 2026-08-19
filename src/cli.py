"""Command-line scanner.

    echo "message text" | python3 src/cli.py
    python3 src/cli.py --file messages.txt
    python3 src/cli.py --file messages.txt --json > verdicts.jsonl
    python3 src/cli.py --benchmark

Exists because a detector that only runs inside a Streamlit page cannot be piped,
scripted, or timed. Exit status is 0 if nothing was flagged and 1 if anything was,
so it composes with shell tooling.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from detector import Detector  # noqa: E402

RED, YELLOW, GREEN, DIM, RESET = "\033[31m", "\033[33m", "\033[32m", "\033[2m", "\033[0m"


def read_messages(args: argparse.Namespace) -> list[str]:
    if args.file:
        text = Path(args.file).read_text(encoding="utf-8", errors="replace")
        return [ln.strip() for ln in text.splitlines() if ln.strip()]
    if args.message:
        return [" ".join(args.message)]
    if not sys.stdin.isatty():
        return [ln.strip() for ln in sys.stdin if ln.strip()]
    return []


def benchmark(detector: Detector) -> None:
    """Throughput matters for deployment: a gateway filter has a latency budget,
    and a phone has a battery."""
    samples = [
        "Whish: fi 7awale 250 dollar 3am tentazrak. Fout 3al link w 7ott el PIN.",
        "تنبيه من البنك: تم تعليق حسابك. أكد هويتك فوراً عبر الرابط.",
        "Hi, are we still meeting at the office tomorrow at 9?",
        "BLOM Bank: your account is suspended. Verify at blom-verify.info now.",
        "Wselet 7awaltak 150 dollar 3a OMT. El reference 8842190. Shoukran.",
    ]
    for _ in range(20):  # warm caches so the first-call cost isn't measured
        detector.predict(samples[0])

    n = 2000
    start = time.perf_counter()
    for i in range(n):
        detector.predict(samples[i % len(samples)])
    elapsed = time.perf_counter() - start

    per_msg = elapsed / n * 1000
    print(f"messages scanned:   {n}")
    print(f"total time:         {elapsed:.2f} s")
    print(f"per message:        {per_msg:.3f} ms")
    print(f"throughput:         {n / elapsed:,.0f} messages/second (single core)")
    print(f"\nFor scale: at this rate one core handles roughly "
          f"{n / elapsed * 86400 / 1e6:.1f}M messages/day.")
    print("Runs entirely on CPU with no network calls, so it is deployable on a")
    print("handset or an on-premise gateway rather than requiring a cloud round trip.")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Scan SMS/WhatsApp messages for Lebanese scam patterns.",
        epilog="Exit status: 0 = nothing flagged, 1 = at least one message flagged.",
    )
    ap.add_argument("message", nargs="*", help="message text (or use --file / stdin)")
    ap.add_argument("--file", help="file with one message per line")
    ap.add_argument("--json", action="store_true", help="emit JSONL for piping")
    ap.add_argument("--quiet", action="store_true", help="only show flagged messages")
    ap.add_argument("--benchmark", action="store_true", help="measure throughput")
    args = ap.parse_args()

    detector = Detector()
    if detector.pipeline is None:
        print("warning: no trained model found; English falls back to rules. "
              "Run `python3 src/train.py` first.", file=sys.stderr)

    if args.benchmark:
        benchmark(detector)
        return

    messages = read_messages(args)
    if not messages:
        ap.print_help()
        sys.exit(2)

    flagged_count = 0
    for text in messages:
        v = detector.predict(text)
        flagged_count += v.flagged

        if args.json:
            print(json.dumps({
                "text": text, "flagged": v.flagged, "label": v.label,
                "language": v.language, "method": v.method, "reasons": v.reasons,
                "explanation": v.explain(),
            }, ensure_ascii=False))
            continue

        if args.quiet and not v.flagged:
            continue

        mark = f"{RED}SCAM{RESET}" if v.flagged else f"{GREEN} ok {RESET}"
        preview = text if len(text) <= 88 else text[:85] + "..."
        print(f"[{mark}] {preview}")
        print(f"        {DIM}{v.language} via {v.method}{RESET}")
        if v.flagged:
            print(f"        {YELLOW}{v.explain()}{RESET}")

    if not args.json and len(messages) > 1:
        print(f"\n{flagged_count}/{len(messages)} flagged")

    sys.exit(1 if flagged_count else 0)


if __name__ == "__main__":
    main()
