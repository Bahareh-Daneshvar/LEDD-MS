"""An online example. Run from the project root with python -m examples.monitor."""
from threadpoolctl import threadpool_limits
from ledd_ms import LEDDMS, at_opening
from experiments.streams import replicate


def follow(blocks, seed):
    stream = iter(blocks)
    model = LEDDMS([next(stream) for _ in range(8)], seed=seed)
    previous = None
    for block in stream:
        event = model.step(block)
        t = event["t"]
        if model.latest["refreshed"]:
            print(t, "Reference renewed", model.latest["R"]["source"])
        if event["started"]:
            reports = at_opening(model, previous, block, event)
            for ref, info in reports.items():
                ranking = event["explanation"][ref]["ranking"]
                print(t, ref, "ranking", ranking, "pooled support", info["supported"])
        elif event["candidate"] and not event["active"]:
            print(t, "Warning")
        previous = block.copy()


if __name__ == "__main__":
    seed, paths, _, _ = replicate(0, 2)
    with threadpool_limits(limits=1):
        follow(paths["pair"], seed)
