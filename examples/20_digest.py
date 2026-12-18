"""20 — A digest: what came since the last one, at each hour.

Readings come every twenty minutes, and a digest of them is due every hour.
``Digest`` has two input ports and one action on each: ``add`` keeps a
reading, ``flush`` gives the lot and starts again::

    connect(sensor.Out, digest.Reading)
    connect(hourly.Tick, digest.Flush)

Two timers feed it, and nothing says which token the runtime hands over
first. ``Digest`` chooses **by time** (see ``19_timeout.py``): the reading of
12:40 is kept before the flush of 13:00, on one worker as on many, and after
a run that was stopped for the night as well.

The reading of the hour and the flush of the hour have the same time. Two
actions that would start together go in the order they are declared: ``add``
is written first, so the reading of the hour is in the digest of that hour.
Declare ``flush`` first and it opens the next one.

Before it flushes, ``Digest`` asks the runtime whether an earlier reading can
still arrive: the next tick of the sensor's timer is twenty minutes away, so
it does not wait.

A run with a timer is told where it ends. Two hours hold eight ticks here:
six readings and two flushes.

Run it::

    wfpy run examples/20_digest.py --logical-time --activations 8
    python examples/20_digest.py

Expected output::

    {'Out': ['hour 1: 3 readings, mean 21.0',
             'hour 2: 3 readings, mean 24.0']}
"""

from wfpy import Port, Tick, action, connect, hours, minutes, run, task, timer, workflow


@timer(every=minutes(20))
class Every20:
    """When a reading is taken."""

    class Ports:
        Tick = Port[Tick](direction="out")


@timer(every=hours(1))
class Hourly:
    """When a digest is due."""

    class Ports:
        Tick = Port[Tick](direction="out")


@task
class Sensor:
    """Take a reading: a degree more each time."""

    class Ports:
        In = Port[Tick](direction="in")
        Out = Port[float](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def read(self, tick: Tick) -> float:
        return 20.0 + tick.index


@task
class Digest:
    """Keep the readings, and give their mean at each flush."""

    readings: tuple = ()  # default -> state

    class Ports:
        Reading = Port[float](direction="in")
        Flush = Port[Tick](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"Reading": 1}, produces={})
    def add(self, reading: float) -> None:
        self.readings += (reading,)

    @action(consumes={"Flush": 1}, produces={"Out": 1})
    def flush(self, tick: Tick) -> str:
        readings, self.readings = self.readings, ()
        mean = sum(readings) / len(readings) if readings else 0.0
        return f"hour {tick.index + 1}: {len(readings)} readings, mean {mean:.1f}"


@workflow(outputs={"Out": str})
def hourly_digest() -> None:
    every20 = Every20()
    hourly = Hourly()
    sensor = Sensor()
    digest = Digest()
    connect(every20.Tick, sensor.In)
    connect(sensor.Out, digest.Reading)
    connect(hourly.Tick, digest.Flush)
    connect(digest.Out, "Out")


if __name__ == "__main__":
    print(run(hourly_digest, clock="logical", activations=8))
