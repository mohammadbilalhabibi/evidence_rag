# All numbers again

These commands compute the tables and most numbers of the [README](../README.md) again, in this order. They need the installation from "Run it
yourself" and take many hours on a laptop. The lines with `#` only explain the command below them.

Two kinds of stored results can not be made again with this repository. The sorting and reading of questions by a language model was done once,
outside of it, and only the verdicts are stored (`results/question_kinds.json`, `results/failed_questions.json`). The first run of the network that
checks the answers (`results/checker_first_run.json`) used a smaller version of the network and an older form of the test; both are not part of the
project any more.

## The EU reports

```powershell
# the image model is only needed here, 1 GB
python -m evidence_rag.download hr models llama vision
python -m evidence_rag.build hr --images 1024
# the larger pictures, only to compare the sizes
python -m evidence_rag.build hr --only-images --images 2048
# German questions to English
python -m experiments.translate hr
python -m experiments.scores hr --system bm25 e5 colbert vision1024 vision --languages en de de_en
python -m experiments.scores hr --system bm25_given colbert_given colbert512_given --languages en de
# finding the page
python -m experiments.retrieval hr
# German questions in everyday words
python -m experiments.everyday hr
# trains and measures the box marker
python -m experiments.boxes hr
python -m experiments.boxes hr --pictures
# hides pages and marks the places
python -m experiments.trials hr --language en
python -m experiments.trials hr --language de_en
python -m experiments.trials hr --language en --pictures
python -m experiments.trials hr --language de_en --pictures
# trains the judge, "not found"
python -m experiments.outcomes hr
python -m experiments.outcomes hr --pictures
# short answers with both instructions
python -m experiments.answers hr --language en --questions 40
python -m experiments.answers hr --language de_en --questions 40
python -m experiments.answers hr --language en --questions 40 --always
python -m experiments.answers hr --language de_en --questions 40 --always
# mistakes of the network that checks answers
python -m experiments.support hr
# text against text and pictures, my four rules
python -m experiments.compare hr
# charts and closer looks
python -m experiments.figures
# fills the tables of the README and of this folder
python -m experiments.report
```

`--pictures` is the second version with the pictures of the pages; `compare` needs both.

## The aircraft manuals

`results/frozen.json` holds the state of the code, the models and the data before the final test (written by
`python -m experiments.freeze --system "text"`; an existing file is not overwritten). For the manuals run
`python -m evidence_rag.download industrial vision` and `python -m evidence_rag.build industrial --images 1024`, then the commands from
`experiments.translate` on with `industrial`:

- `scores` only in the first form and without `vision`, `answers` with 100 questions, and without `everyday` and `support`;
- at the end `experiments.figures` twice, the second time with `--same-text`.

The programs of the final test stop if the code, the trained models or the results on the EU reports are not the ones in `frozen.json`, or if a result
exists already. After the commands above both are true. To run them anyway, give a reason first; it is written into the result:
`$env:EVIDENCE_AGAIN = "your reason"` (in cmd: `set EVIDENCE_AGAIN=your reason`). Eight files that only show, count or explain results are not part of this check: `app.py`,
`show.py`, `report.py`, `figures.py`, `review.py`, `prepared.py`, `speed.py` and `freeze.py`. Some of them were written further after the test, for
example `figures.py` for the closer looks. `python -m experiments.freeze --check` compares the other files with the frozen state.

The last ones are `python -m experiments.speed industrial --no-answers`, `python -m experiments.speed hr` and, for the 20 examples,
`python -m experiments.prepared industrial`. Then run `python -m experiments.report` once more: it writes the times and the closer looks into the
texts.
