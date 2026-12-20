"""Rejoue les études de développement ; le test exige une option explicite."""
import argparse
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("neu", "skab", "all"), default="all")
    parser.add_argument("--download-skab", action="store_true")
    parser.add_argument("--final-skab", action="store_true")
    args = parser.parse_args()
    if args.final_skab and args.task != "skab":
        parser.error("--final-skab exige --task skab")
    start = time.perf_counter()
    if args.task in ("neu", "all"):
        from .neu.replay import main as replay_neu
        replay_neu()
    if args.task in ("skab", "all"):
        from .maintenance import replay
        replay(download=args.download_skab, final=args.final_skab)
    print(f"Durée totale : {time.perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()
