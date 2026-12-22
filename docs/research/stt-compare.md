# Speech-to-text: Parakeet vs Whisper large-v3-turbo (2026-11-09)

Test set: 41 single-speaker test clips (one English speaker with an accent,
recorded through the bot's own capture path), run through `bench/stt_compare.py`
with three Whisper prompt styles.

| | Parakeet (current) | Whisper turbo, no prompt | Whisper, prompt = sentence with names | Whisper, prompt = list of names |
|---|---|---|---|---|
| long sentences | good; "tricks"→"tracks", the persona's name misspelled | slightly better | slightly better; names right | as good |
| short clips ("Sure.", "Nice.") | right | becomes "Thank you." / "-" | becomes "Thank you." | **3/41 looped nonsense** ("Tandem, Tandem, …") |
| language | sometimes outputs another language for short English clips | English | English | English |
| p50 latency (through gateway) | ~580 ms | ~470 ms | ~470 ms | ~610 ms |

Decision: stay on Parakeet. Whisper invents short lines ("Thank you."), which is
worse for a meeting bot than an occasional misspelled name. Lines Parakeet hears as
another language are dropped by the decider's English check. `stt.hints` (names as
the prompt) is available for prompt-taking models. If you use it, pass a sentence,
not a bare list of names, which makes Whisper loop.
