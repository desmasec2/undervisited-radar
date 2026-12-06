# Undervisited Radar

A forecaster for the make.fun bounty "Undervisited Radar: Rank the Next
Roblox Breakout". The program reads one snapshot of game records from
`/input/<id>.in` and writes a ranked shortlist of at most 10 game ids to
`/output/<id>.out`: the games under 25,000 total visits it expects to pass
100,000 visits within the 30 days after the snapshot, likeliest first. An
empty list is written when the snapshot looks like a week in which nothing
breaks out.

## How it works

`main.py` (Python 3, standard library only) scores every eligible game with
a gradient-boosted tree ensemble fitted on the contest's twelve public
practice snapshots. The features describe each game's last fourteen days:
recent visit rates, growth and acceleration of the daily counts, how spiky
or consistent the traffic is, the share of visits that became favorites,
average session length, the game's age, and how far it still has to climb
to reach 100,000 visits. A platform-drift feature, the median growth of the
snapshot's established games, tells the model what kind of week it is
looking at.

The model's per-game breakout probabilities are then turned into a list by
expected score: for each candidate list length from 0 to 10, the program
estimates the contest score over simulated outcome sets drawn from its own
probabilities and keeps the length with the best expectation. That is what
lets it answer with an empty list on a dead week and with a short, precise
list on a quiet week instead of always naming ten games.

The program is deterministic, reads no network, and runs each snapshot
well inside the 2-second cap.

## Layout

- `main.py` — the entrypoint: features, the fitted ensemble, the
  expected-score list builder, and the file input/output the harness
  expects.
- `LICENSE` — MIT.
