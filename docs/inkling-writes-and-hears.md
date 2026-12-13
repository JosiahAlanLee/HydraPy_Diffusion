# Teaching a local language model to write music, and then to hear it

13 December 2026

## Summary

Inkling 2 Mini, a language model small enough to run on one Mac, writes two-to-five-minute tracks for a tracker
synthesizer and can now listen to its own renders. Its weights were never changed. Writing came from a guide, a
validator and a work loop; hearing came from a 21-million-parameter adapter trained in about 2.5 hours on the same Mac.

- **Writing:** of 85 music-writing jobs so far, 59 finished and 26 failed. All but one of the failures were jobs that
  ran out of rounds or stopped without finishing.
- **Hearing:** on music it never trained on, its answers match human captions 1.6 to 2.9 times better with the real
  audio than with another clip's audio, depending on the question.
- **Limits:** it hears what kind of music it made and how the low end and top end are balanced. It does not yet hear
  harshness, distortion or stereo.

This is a record of what worked, what failed and the numbers. The music is for the soundtrack of a game in development.

## The setup

Everything runs on two machines at home: a Mac that runs the model and a PC that renders and measures audio.

| Piece | What it is |
|---|---|
| Model | Inkling 2 Mini, 4-bit quantised, served by oMLX on a Mac Studio (M4 Max, 36 GB). It generates about 70 tokens per second. |
| Instrument | [Leviathan](https://github.com/JosiahAlanLee/Leviathan), a tracker synthesizer written in Rust: 35 sound machines, 8 lanes, 64-row patterns. A track is one JSON project file, and a command-line build validates and renders it with no window. |
| Render machine | A PC with an RTX 4090 renders each project, measures the result and computes audio features. |
| Queue | A job is a folder with a brief. The Mac runs one job at a time, and the model takes turns on the GPU with other work. |

The training audio and the owner's own recordings stay on the machine that holds them. Only audio features, which are
arrays of numbers, move between the two.

## Writing: how a language model plays a synthesizer

The model writes music by editing files in a job folder and running a check on them until it passes. None of this
needed training.

**What a job folder holds**

- A brief: the piece wanted, its length and tempo, and the hard rules.
- A compact composer's guide (19 KB): rules in priority order, exact project syntax, tested parameter ranges for each
  sound machine, and mix targets.
- The full manual (61 KB), which the model searches when it needs a detail.
- The project schema and a validator script.
- Two working example generators whose output the owner had approved by ear.

**How a job runs**

1. The model reads the brief and the guide, then looks things up with file tools: read, search, write and replace.
2. It writes a short Python generator that builds the patterns and writes the project file, so it never types
   thousands of pattern cells by hand.
3. It runs the check command. The generator runs, the validator reads the project, and any error comes back as text.
4. It fixes what the validator named and repeats until the check passes. Then it writes notes on what it made and what
   it was unsure about.

**The first job** (2 December 2026) asked for two 120-second pieces. The model took 59 rounds: 68 file reads, 32
searches, 6 writes and 10 edits. It generated 20,400 tokens in about 5 minutes, inside a 17-minute job, and both
projects validated.

**All 85 jobs**

| Outcome | Jobs |
|---|---|
| Finished | 59 |
| Ran out of rounds | 22 |
| Stopped without declaring the job finished | 3 |
| Used up its thinking allowance | 1 |

A finished job took a median of 8 minutes and about 15,400 generated tokens. The jobs covered single tracks,
five-minute extended versions, and duets in which two runs of the model took turns on one project.

## Hearing: giving a frozen model ears

A small trained adapter that feeds audio into the model's input works; a linear map into its hidden states did not.
Until 3 December 2026 the model composed without hearing anything and revised from measurements alone.

**The parts**

- **Audio encoder:** MERT-v1-330M. Each clip is 30 seconds at 24 kHz mono. Hidden layers 6 to 18 are averaged and
  pooled into 8 time segments of 1,024 numbers each.
- **Training data:** 21,639 MagnaTagATune clips with 62,503 training captions from LP-MusicCaps.
- **Held-out test:** Song Describer, 706 clips with 1,106 captions written by people, never trained on.

**Attempt 1: a linear map into hidden states (failed).** One ridge regression predicted, from a clip's features, the
hidden states the model holds after reading that clip's caption. The predicted vectors were written over 8 placeholder
tokens after the first 6 of the model's 24 layers. Retrieval on the held-out set was at chance (0.5%). With audio
injected, the model mostly reported "a repetitive, chant-like sequence of syllables, da, ta, na, la". Ridge regression
predicts the average, so every clip produced nearly the same 8 vectors.

**Attempt 2: a trained adapter into the input (works).** A small network of about 21 million parameters turns the 8
segments into 32 audio tokens. They are written into the model's input embeddings, in place of 32 placeholder words in
the user's message. The model stays frozen and only the adapter learns, from the ordinary next-token loss on the
caption as the model's answer. It is taught by whether the model then says the right thing.

- **Training:** 6,000 steps at batch size 2, about 2.5 hours on the Mac, with peak memory of 26.5 GB.
- **Gradients through the server's kernels:** the inference server runs the model on custom Metal kernels that have no
  backward pass. Each kernel has a plain fallback path. Making the kernels take that path, still on the GPU, gave
  gradients without changing the server.
- **The expert router:** the model picks 8 of its 128 experts per token, and that choice cannot be differentiated.
  Holding the choice constant was enough.

**Results on 60 held-out clips.** The score is the share of the human caption's instrument, genre, mood and tempo
words that the model's answer uses.

| Question | Real audio | Another clip's audio | No audio |
|---|---|---|---|
| Describe this music in one sentence. | 0.191 | 0.076 | 0.004 |
| What instruments do you hear? | 0.195 | 0.068 | 0.023 |
| What is the mood of this music? | 0.111 | 0.039 | 0.038 |
| Is the tempo slow, medium or fast? | 0.128 | 0.078 | 0.027 |

Real audio beats another clip's audio on every question, including mood and tempo, which the adapter was never trained
to answer. A jazz clip with a solo saxophone introduction came back as "a blend of jazz and blues, with a captivating
saxophone solo". Sixty clips show that the effect is real, not its exact size.

## Listening to its own music

The first adapter could say what kind of music the model had made, but not what was wrong with it.

On twelve of the model's own renders it answered "electronic beats and ambient sounds", "no vocals" and a slow tempo.
That is a fair read of dark, industrial tracker music from an adapter trained mostly on mainstream recordings. Three
things were missing:

- **It stopped answering questions.** Every training answer had been a caption, so with audio present it answered "is
  anything harsh?" with a caption.
- **Revisions sounded the same to it.** Four versions of one track drew near-identical answers.
- **It missed harshness.** A track flagged for sharp clanks at 4 to 10 kHz came back as "serene".

**Teaching it mix problems.** The next version trained on questions with answers instead of captions: tag questions
from the public clips, and engineer's questions from a set of labelled mix problems.

- **Synthetic problems with exact labels:** 193 thirty-second windows from 37 tracks, each kept as it is and in 12
  processed copies. The treatments were shelves, a resonant peak, mid EQ, width changes, heavy compression, soft
  clipping and low-pass filters. That made 2,509 rows, each with its treatment and measurements.
- **Real problems, measured:** 891 windows from 59 of the owner's raw live recordings. None were clipped. They were
  quiet and uneven, and 34 windows held a steady high tone for more than 2 seconds.

Building the labelled set showed two things on its own. Heavy, fast compression adds about 11 dB above 8 kHz. And the
encoder cannot hear stereo width at all, because it takes mono audio.

**Result on four held-out tracks** (version 3 of the adapter, 3,000 training steps, 40 answers per row). Each figure
is the share of answers that match the label.

| Asked about | Real audio | Another window's audio | Always the commonest answer |
|---|---|---|---|
| Low end | 0.70 | 0.45 | 0.53 |
| Top end | 0.62 | 0.35 | 0.47 |
| Harshness | 0.65 | 0.65 | 0.65 |
| Distortion | 0.80 | 0.75 | 0.80 |
| Dynamics | 0.78 | 0.78 | 0.78 |

The adapter now answers the question it is asked, and it hears tonal balance. On harshness, distortion and dynamics it
does no better than always giving the commonest answer. The same adapter, unchanged, shows the same pattern on the
publisher's original weights, which it was not trained against.

## Closing the loop

A track now goes round a loop, and the model revises from a report that puts what it heard beside what was measured.

1. **Compose.** The model writes or edits its generator until the project validates.
2. **Render.** The render machine plays the project through the game's own audio path at a fixed loudness (-21.5 LUFS).
3. **Measure.** It computes how the energy divides between sub, low, mid and high bands, runs a hearing-comfort check
   (limits on harsh high-frequency energy, sharp transients and steady high tones), and scores the track with a taste
   model built from the owner's music archive.
4. **Listen.** Audio features go to the Mac, and the adapter answers six questions about the track.
5. **Revise.** A hearing report lists the answers and the measurements. For each measurement over a limit, it names
   the matching fix from the composer's guide.

**A revision that went wrong, and why.** After hearing the first version of one track, the model asked for the sub
down and the mids up. It was right about the problem: the sub band held 66% of the energy. Its fix was to move faders:
sub down, bass line and melody up. The sub share fell to 60%, but the mids fell too, from 12.7% to 11.0%, and the
track got darker. Hearing that revision, it said again: "I hear a sub-bass dominating the mix" and "I'd turn the sub
down and bring the mids up."

The cause was register. Its bass line sat at 65 to 117 Hz, which is in the low band. Turning up a line cannot raise a
band the line has no energy in. The next brief gave it a table of where each of its lines sat in the spectrum, and
said that raising the mids takes notes an octave up or brighter sounds.

## Limits, and what comes next

The hearing is real but coarse, and three limits shape everything built on it.

- **Coarse words.** It reports weight, brightness and mood. It does not report harshness, distortion, crushed
  dynamics, rhythm or harmony. Time resolution is 8 segments per 30 seconds, about 4 seconds each.
- **Mono.** The encoder takes mono audio, so stereo placement reaches the model only as measurements.
- **One sound per conversation.** Given four different sounds in one conversation, the model described the first and
  repeated that sentence for the other three, in either order. Each listen therefore runs as a fresh, single-sound
  request, and its words are passed back as text.

Next is practice instead of single jobs: long sessions in which the model plays short studies on one sound machine at
a time, hears each take within seconds and keeps a page of lessons in its own words. The aim is a player's feel for
the instrument.

## Where the code is

The ears code and the two original process records are in this repository, and the synthesizer has its own.

| What | Where |
|---|---|
| Adapter training and evaluation, the failed linear map, the listening script, the feature and mix-dataset scripts | [`pipeline/ears/`](../pipeline/ears/) |
| Process record: the ears | [09 Inkling's ears](process/09-inkling-ears.md) |
| Process record: labelled mix problems | [10 Hearing mix problems](process/10-hearing-mix-problems.md) |
| The synthesizer, and its guide to writing projects | [Leviathan](https://github.com/JosiahAlanLee/Leviathan), [WRITING_PROJECTS.md](https://github.com/JosiahAlanLee/Leviathan/blob/main/docs/WRITING_PROJECTS.md) |

Not published: the audio, the features, the trained adapter weights (88 MB), and the training and evaluation scripts
for version 3 of the adapter.
