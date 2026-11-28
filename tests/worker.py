"""Subprocess worker for process-boundary tests. Never touches real effects:
the 'effect' is a line appended to a local file."""

import sys
import time

sys.path.insert(0, ".")
from toolcall_guard import Guard, Ledger


def main():
    mode, db, effects, key = sys.argv[1:5]
    if mode == "begin_then_die":
        import os
        g = Guard(Ledger(db))

        def die_midflight(x):
            open(effects, "a").write(x + "\n")  # effect lands
            os._exit(42)  # hard kill before the outcome write

        w = g.wrap(die_midflight, key_fn=lambda x: key)
        w("effect")
    elif mode == "recover_and_try":
        g = Guard(Ledger(db))
        recovered = g.recover()  # probe mode

        def die_midflight(x):
            open(effects, "a").write(x + "\n")

        w = g.wrap(die_midflight, key_fn=lambda x: key)
        try:
            w("effect")
            print("EXECUTED")
        except Exception as e:
            print(type(e).__name__)
        print("recovered:", recovered)
    elif mode == "race":
        g = Guard(Ledger(db))
        state = g.ledger.begin(key, g.owner)
        print(state)
        time.sleep(0.2)


if __name__ == "__main__":
    main()
