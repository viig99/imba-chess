# imba-chess

Chess sequence modeling, search self-play and evaluation against Stockfish.

[Watch Inside One Move](Inside-One-Move.mp4?raw=true) · 38 seconds

[![Imba's initial move probabilities and the three leading moves on the board](docs/inside-one-move.png)](Inside-One-Move.mp4?raw=true)

The [AEL specification](.ael/system.k) is the project record. Start at the
[research priorities](.ael/research/priorities.k) for the current confidence
assessment or the [SF2600 protocol](.ael/evaluation/evaluation.k) for evaluation.

Run these commands from the repository root.

```sh
ael map
ael inspect decision.research_focus --full
ael inspect flow.preference_campaign --full
ael check --strict
```
