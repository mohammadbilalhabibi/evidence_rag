# Where does it say that?

![CI](../../actions/workflows/ci.yml/badge.svg)

**A small program that finds the place that proves an answer in long technical documents, draws a box around it, and
tries to say "not found" when there is no proof.** You can ask in English or in German. Everything runs on an ordinary laptop:
no cloud, no paid service.

![Four real questions: a right place, a German question, "not found", and a wrong place](docs/demo.gif)

<sub>Four of the 20 prepared examples, chosen to show each kind of reply: a right place, a German question, "not found", and a wrong
place. Orange: marked by the program. Blue, dashed: marked by people. Pages from U.S. military technical orders, approved for
public release; distribution is unlimited.</sub>

At the very end I asked 283 English questions about 27 aircraft manuals, once. Of every 100,
**<!-- N:industrial_final/languages/en/methods/judge/ends/complete/right place -->32<!-- /N --> ended at the right place, <!-- N:industrial_final/languages/en/methods/judge/ends/complete/wrong place -->38<!-- /N --> at a wrong place and <!-- N:industrial_final/languages/en/methods/judge/ends/complete/not found -->30<!-- /N --> with "not found"**. Of 100 answers <!-- N:industrial_final/languages/en/methods/judge/ends/complete/right among the answers|interval -->46 (39 to 53)<!-- /N --> pointed to the
right place. Two warnings belong to this result:

- More English answers point to a wrong place (<!-- N:industrial_final/languages/en/methods/judge/ends/complete/wrong place -->38<!-- /N -->) than to the right one (<!-- N:industrial_final/languages/en/methods/judge/ends/complete/right place -->32<!-- /N -->).
- When I hid only the pages with the proof, <!-- N:industrial_final/languages/en/methods/judge/ends/proof missing/wrong place -->50<!-- /N --> of 100 questions still got an answer. In this test "not found" counts as the right reply.

So it suggests a place to look at. Do not trust it without looking. This page shows where it fails.

What works, measured on the same manuals:

- **It often comes near.** Of 100 English questions <!-- N:details/how near the answers come/industrial/en/right document -->60<!-- /N --> got an answer from a right document and <!-- N:details/how near the answers come/industrial/en/right page -->44<!-- /N --> from a right page; for <!-- N:details/how near the answers come/industrial/en/right place -->32<!-- /N --> the box is right as well.
- **The limit for "not found" held about as promised on documents that it was not tuned on.** I had promised: if the whole topic is missing, at most
  20 of 100 questions get an answer. It was <!-- N:industrial_final/both languages together/wrongly answered, topic missing|one -->20.3<!-- /N --> for both languages together (English <!-- N:industrial_final/languages/en/methods/judge/ends/topic missing/wrong place -->23<!-- /N -->, German <!-- N:industrial_final/languages/de_en/methods/judge/ends/topic missing/wrong place -->17<!-- /N -->). One mistake in this test probably makes these
  numbers too high, see below.
- **It marks the place clearly better than simple methods.** On a page that is known to be right the box reaches an area F1 of <!-- N:industrial_final_boxes/methods/trained scorer/f1|decimal -->0.51<!-- /N -->
  (1 is perfect), simple methods <!-- N:industrial_boxes_pictures/methods/best unit by heat map/f1|decimal -->0.29<!-- /N --> to <!-- N:industrial_final_boxes/methods/all text and figures/f1|decimal -->0.41<!-- /N -->. If the proof is a table or a picture, marking all text and figures
  of the page is just as good. People are still better: on pages that two people marked they reach <!-- N:industrial_final_boxes/two people/f1|decimal -->0.65<!-- /N --> with each other, my
  marker <!-- N:industrial_final_boxes/methods/trained scorer/f1 on pages marked by two people|decimal -->0.49<!-- /N -->.
- **A small translation model doubles the quality of the German search:** from <!-- N:industrial_retrieval/systems/text (3 methods)/de/ndcg10 -->21<!-- /N --> to <!-- N:industrial_retrieval/systems/text (3 methods)/de_en/ndcg10 -->43<!-- /N --> (NDCG@10 x 100; English questions reach <!-- N:industrial_retrieval/systems/text (3 methods)/en/ndcg10 -->50<!-- /N -->).

I wanted to know three things:

- **Does a small system know *where* the answer is, and does it notice when there is none?** For about a third of the English questions
  it finds the right place. It notices quite well when the whole topic is missing, and badly when only the proof is missing.
- **What does looking at the picture of a page add over reading its text?** On the manuals nothing that I could measure: <!-- N:industrial_compare/right places/both/difference|points -->+1.1 (-1.2 to +3.5)<!-- /N --> right places of 100.
- **What does a German question about an English manual cost, and what repairs it?** Without a translation the search nearly breaks
  down. With a small translation model in front, German questions reach <!-- N:industrial_final/languages/de_en/methods/judge/ends/complete/right place -->24<!-- /N --> right places of 100, English ones <!-- N:industrial_final/languages/en/methods/judge/ends/complete/right place -->32<!-- /N -->.

## Results

The documents, questions and labels are from [ViDoRe v3](https://huggingface.co/blog/QuentinJG/introducing-vidore-v3)
(licences: see the end of this page). People marked the relevant pages and drew the boxes; before that, a model had sorted out pages that were clearly
not relevant. People also wrote about half of the questions, a language model wrote the others (EU reports: <!-- N:hr_outcomes/questions by author/people/questions|int -->167<!-- /N --> and <!-- N:hr_outcomes/questions by author/a language model/questions|int -->151<!-- /N -->, aircraft manuals: <!-- N:industrial_final/questions by author/people/questions|int -->177<!-- /N --> and <!-- N:industrial_final/questions by author/a language model/questions|int -->106<!-- /N -->).

I tuned everything on 14 EU reports (1,110 pages, 318 questions). Then I wrote down the state of the code and ran the
questions about the 27 aircraft manuals (5,244 pages, 283 questions) once.

The manuals were not completely unknown before this test. When I planned the project, a check of the plan used their questions and labels
to count the kinds of questions and the marked pages, to compute how well "mark the whole page" would do, and to see where the boxes of
people lie on a page. No setting was chosen with these numbers. While building, I used only their texts and page pictures, without questions and labels, to see if the program can
read such PDFs. This showed problems that I repaired before the test:

- Some PDFs name the page size only once for all pages, or hold text outside the visible page.
- The boxes of people were drawn on the whole sheet of paper, although a PDF viewer shows only a part of it.
- The manuals draw a table line as a very short and very thick line, and the PDF library reports a far too large box for it.
  Many tables fell apart: after the repair the program found about twice as many tables in the manuals. In the EU reports
  the number hardly changed.
- Some pages have no text at all. The part that decides about "not found" compares a page with the average of the others; these pages no longer count there.
- Many manuals share the same standard paragraphs, so 21 of the 27 looked like editions of one document. Text that
  occurs in more than three documents no longer counts when related documents are searched (see "topic missing" below).

Numbers in brackets are 95 % intervals over the questions. But the pages that people marked for the questions about the manuals lie in only 26
documents. If I draw whole documents instead of questions, the intervals get wider: <!-- N:details/whole documents drawn/industrial/en/right place|range -->23 to 40<!-- /N --> instead of <!-- N:industrial_final/languages/en/methods/judge/ends/complete/right place|range -->26 to 37<!-- /N --> for the right places of 100 English
questions, and <!-- N:details/whole documents drawn/industrial/en/right among the answers|range -->36 to 55<!-- /N --> instead of <!-- N:industrial_final/languages/en/methods/judge/ends/complete/right among the answers|range -->39 to 53<!-- /N --> for the share of right answers. So for other manuals the uncertainty is larger.

The part of the program that decides between an answer and "not found" is called the judge here. It gives every place a confidence and
answers only above a fixed limit (see "How it works").

### How do 100 questions end?

"Right place" means: the first page is one that people marked for this question, *and* the box fits a human box. "Fits"
means an area F1 of at least 0.35: F1 compares two areas, 0 is no overlap and 1 is the same area. Of the pairs of people who marked the same page (the first two, if there were three), <!-- N:hr_final_boxes/two people/share of pairs with F1 of at least 0.35 -->81<!-- /N --> % reach this value with each other on the EU reports and <!-- N:industrial_final_boxes/two people/share of pairs with F1 of at least 0.35 -->76<!-- /N --> % on the manuals. If two people marked a page, the better match counts.
"Right place" speaks about the page and the box, not about the short answer that the program writes below it. That answer can still be wrong
(see "Short answers").

<!-- TABLE:ends -->
| of 100 questions | right place | wrong place | “not found” | right place, % of the given answers | wrong answers if the topic is missing | wrong answers if only the proof is missing |
| --- | :-: | :-: | :-: | :-: | :-: | :-: |
| aircraft manuals (final test), English | 32 | 38 | 30 | 46 (39 to 53) | 23 | 50 |
| aircraft manuals (final test), German | 24 | 30 | 46 | 44 (36 to 52) | 17 | 36 |
| EU reports (tuning), English | 37 | 30 | 33 | 55 (48 to 62) | 22 | 42 |
| EU reports (tuning), German | 29 | 27 | 44 | 51 (44 to 59) | 18 | 32 |
<!-- END -->

"Topic missing": all documents with the answer are hidden, and with them their relatives: documents with the same title or
with at least 10 % of their word sequences (eight words each) in common. "Only the proof is missing": just the marked pages and
their neighbours are hidden, the rest of the document stays. In both cases "not found" counts as the right reply.

**One relative was missed.** After the final test it turned out that the file `AFD-091005-056` is a checklist (TO 00-25-172CL-2) that belongs to the
manual TO 00-25-172. The program knows the title of a document only from its file name, so it did not notice this, and the two share too few
word sequences. For <!-- N:details/a relative stayed visible/questions|of -->96 of 283<!-- /N --> questions about the manuals a relative therefore stayed visible although the topic should have been missing. I
repeated nothing and replaced no number; what this changes is written below at the promised limit.

On the EU reports every question was judged by models that had not learned from questions about the same reports. Pages of these reports
were in the training of the judge only as wrong places for other questions. (<!-- N:hr_final_boxes/questions with pages in two parts of the cross-validation|int -->14<!-- /N --> questions have pages in two groups of reports; for them this is
true for one of the two groups.) But I also chose the limit and all settings with these questions, so their rows
are a little too good, and the promised limit (at most 20 wrong answers for 100 questions if the topic is missing) holds there by construction. Only
the aircraft manuals test it.

![How 100 questions end, and what is wrong with the wrong places](docs/ends.png)

- **On new documents fewer than half of the answers are right.** On the EU reports it was a little more than half. A part of the
  wrong places is close: of 100 English questions about the manuals, <!-- N:details/ends/industrial/en/right page, wrong box -->12<!-- /N --> end on the right page with a wrong box and <!-- N:details/ends/industrial/en/right document, wrong page -->16<!-- /N --> on another
  page of the right document.
- **The limit held about as promised for the case it was made for.** I had promised at most 20 wrong answers for 100 questions whose
  topic is missing. On the manuals it was <!-- N:industrial_final/both languages together/wrongly answered, topic missing|one -->20.3<!-- /N -->, both languages together (interval <!-- N:industrial_final/both languages together/wrongly answered, topic missing|range -->16 to 25<!-- /N -->): <!-- N:industrial_final/languages/en/methods/judge/ends/topic missing/wrong place -->23<!-- /N --> in English, <!-- N:industrial_final/languages/de_en/methods/judge/ends/topic missing/wrong place -->17<!-- /N --> in German.
- **This <!-- N:industrial_final/both languages together/wrongly answered, topic missing|one -->20.3<!-- /N --> is probably too high,** because of the missed relative: <!-- N:details/a relative stayed visible/both languages/wrong answers that point to it|of -->31 of 115<!-- /N --> wrong answers point to a relative that should have been hidden. I
  calculated two other values after the final test, only from stored results. The questions without this problem alone give <!-- N:details/a relative stayed visible/both languages/wrongly answered/without these questions|one -->16.8<!-- /N --> (interval <!-- N:details/a relative stayed visible/both languages/wrongly answered/without these questions|range -->12 to 22<!-- /N -->),
  but they are only a part of the 283 and may be easier or harder than the rest. If I take the pages of the relative out of the ten stored pages of each question, all questions together give <!-- N:details/a relative stayed visible/both languages/wrongly answered/without its pages|one -->15.2<!-- /N -->
  (<!-- N:details/a relative stayed visible/both languages/wrongly answered/without its pages|range -->11 to 19<!-- /N -->). This is only an estimate, because no other page moves up into the ten.
- **If only the proof is missing, the program is fooled far too often:** <!-- N:industrial_final/languages/en/methods/judge/ends/proof missing/wrong place|interval -->50 (45 to 56)<!-- /N --> of 100 English questions got an answer. The likely
  reason: the rest of the document still talks about the topic, so its best page looks good. A part of these answers may even be right,
  because people did not mark every page.
- **Questions that people wrote work much better** than questions that a language model wrote. English questions: <!-- N:details/by author/industrial/steps/en/people/right place|interval -->42 (35 to 50)<!-- /N --> against <!-- N:details/by author/industrial/steps/en/a language model/right place|interval -->14 (8 to 21)<!-- /N --> right places of 100 on the manuals. See the next section.

![What refusing more brings](docs/refusing.png)

Saying "not found" more often makes the remaining answers better, but slowly: if the program refuses half of the English questions about
the manuals, <!-- N:industrial_final/languages/en/methods/judge/trade-off/5/right among the answers -->53<!-- /N --> % of the other half are right (German: <!-- N:industrial_final/languages/de_en/methods/judge/trade-off/5/right among the answers -->44<!-- /N --> %). The chart shows the English questions.

### Why do questions written by a language model fail on the manuals?

I looked for the reason after the final test; nothing was changed because of it. These questions are lost while the program looks for the page, not
at the box. About half of the difference can be explained: <!-- N:details/by author/industrial/how definite: right places and questions/broad/a language model/1|int -->41<!-- /N --> of these <!-- N:industrial_final/questions by author/a language model/questions|int -->106<!-- /N --> questions are so broad that many pages could answer them, but only a few
pages are marked, and they use other words than the manual. (A larger language model outside of this project decided which questions are broad; no
person has checked this.) I do not know the reason for the other half. The numbers, and how the questions were
sorted, are in [docs/questions_by_a_language_model.md](docs/questions_by_a_language_model.md).

### Saying "not found"

<!-- TABLE:refusal -->
| English questions: confidence | aircraft manuals (final test): AUROC, topic / proof missing | aircraft manuals (final test): right / wrong / not found | aircraft manuals (final test): wrong answers, topic / proof missing | EU reports (tuning): AUROC, topic / proof missing | EU reports (tuning): right / wrong / not found | EU reports (tuning): wrong answers, topic / proof missing |
| --- | :-: | :-: | :-: | :-: | :-: | :-: |
| **judge with all signals** | 0.80 / 0.66 | 32 / 38 / 30 | 23 / 50 | 0.80 / 0.68 | 37 / 30 / 33 | 22 / 42 |
| BM25, best score per question length | 0.75 / 0.61 | 15 / 22 / 63 | 10 / 22 | 0.74 / 0.61 | 23 / 30 / 47 | 20 / 36 |
| e5-small, best similarity | 0.74 / 0.61 | 8 / 8 / 83 | 2 / 9 | 0.73 / 0.63 | 26 / 28 / 46 | 20 / 33 |
| ColBERT, best score | 0.73 / 0.62 | 11 / 16 / 74 | 6 / 12 | 0.69 / 0.60 | 16 / 21 / 63 | 18 / 26 |
| joined rank of the three methods (computed after the final test) | 0.73 / 0.65 | 20 / 21 / 58 | 16 / 20 | 0.67 / 0.61 | 24 / 15 / 62 | 21 / 25 |
<!-- END -->

AUROC says how well the confidence separates questions with an answer from questions without one (0.5 is guessing, 1 is perfect). For German
questions the judge reaches <!-- N:industrial_final/languages/de_en/methods/judge/AUROC/topic missing|decimal -->0.76<!-- /N --> (topic missing) and <!-- N:industrial_final/languages/de_en/methods/judge/AUROC/proof missing|decimal -->0.63<!-- /N --> (proof missing) on the manuals, <!-- N:hr_final/languages/de_en/methods/judge/AUROC/topic missing|decimal -->0.78<!-- /N --> and <!-- N:hr_final/languages/de_en/methods/judge/AUROC/proof missing|decimal -->0.67<!-- /N --> on the EU reports. The missed relative also touches the
columns "topic missing" of the manuals: without these questions the judge reaches <!-- N:details/a relative stayed visible/en/AUROC/without these questions|decimal -->0.85<!-- /N --> instead of <!-- N:industrial_final/languages/en/methods/judge/AUROC/topic missing|decimal -->0.80<!-- /N --> (German: <!-- N:details/a relative stayed visible/de_en/AUROC/without these questions|decimal -->0.80<!-- /N --> instead of <!-- N:industrial_final/languages/de_en/methods/judge/AUROC/topic missing|decimal -->0.76<!-- /N -->).

The BM25 score is divided by the summed weight of the words in the question (rare words weigh more), the ColBERT score by the number of word
pieces of the question. The bullets speak about English questions if they do not say something else.

- **The limit of the judge carries over to new documents, the limits of BM25, e5-small and ColBERT do not.** All of them got their limit from the
  same rule on the EU reports. On the manuals these three raw scores say "not found" to <!-- N:industrial_final/languages/en/methods/BM25, best score per question length/ends/complete/not found -->63<!-- /N --> to <!-- N:industrial_final/languages/en/methods/e5-small, best similarity/ends/complete/not found -->83<!-- /N --> % of the questions that do have an
  answer, the judge to <!-- N:industrial_final/languages/en/methods/judge/ends/complete/not found -->30<!-- /N --> % (German questions: <!-- N:industrial_final/languages/de_en/methods/BM25, best score per question length/ends/complete/not found -->82<!-- /N --> to <!-- N:industrial_final/languages/de_en/methods/e5-small, best similarity/ends/complete/not found -->92<!-- /N --> % and <!-- N:industrial_final/languages/de_en/methods/judge/ends/complete/not found -->46<!-- /N --> %). Because they refuse so much, they also give fewer wrong answers there (fourth column).
- **The joined rank of the search is a strong simple rival.** I added this row after the final test. A page that all three methods put at the top gets the
  best score, whatever the documents are. This is probably why its limit carries over as well: <!-- N:details/joined rank alone/hr/en/ends/complete/not found -->62<!-- /N --> % "not found" on the EU reports, <!-- N:details/joined rank alone/industrial/en/ends/complete/not found -->58<!-- /N --> % on the manuals. It gives fewer answers
  than the judge. If the judge may give only as many, no clear difference can be seen on the manuals: of 100 answers the judge has <!-- N:details/joined rank alone/industrial/en/same number of answers/judge minus joined rank|points -->+6.8 (-0.1 to +13.4)<!-- /N --> more right ones
  in English, <!-- N:details/joined rank alone/industrial/de_en/same number of answers/judge minus joined rank|points -->+0.0 (-9.9 to +10.1)<!-- /N --> in German. The judge is better at noticing that the topic is missing (AUROC <!-- N:details/joined rank alone/industrial/en/AUROC, judge minus joined rank/topic missing|signed -->+0.07 (+0.05 to +0.10)<!-- /N --> in English, <!-- N:details/joined rank alone/industrial/de_en/AUROC, judge minus joined rank/topic missing|signed -->+0.06 (+0.04 to +0.08)<!-- /N --> in German). If only the proof is missing it gains little: <!-- N:details/joined rank alone/industrial/en/AUROC, judge minus joined rank/proof missing|signed -->+0.01 (-0.01 to +0.03)<!-- /N --> and <!-- N:details/joined rank alone/industrial/de_en/AUROC, judge minus joined rank/proof missing|signed -->+0.02 (+0.00 to +0.04)<!-- /N -->.
- **The judge may also choose another of the ten best pages.** If nothing is refused, this brings <!-- N:industrial_final/languages/en/methods/judge/trade-off/0/right among the answers -->37<!-- /N --> right places of 100 instead of <!-- N:industrial_final/languages/en/methods/BM25, best score per question length/trade-off/0/right among the answers -->34<!-- /N --> on the manuals: <!-- N:details/joined rank alone/industrial/en/nothing refused, judge minus order of the search|points -->+2.8 (+0.0 to +6.0)<!-- /N --> in English, <!-- N:details/joined rank alone/industrial/both languages/nothing refused, judge minus order of the search|points -->+3.2 (+0.7 to +5.8)<!-- /N --> in both languages together.
- **With only the proof missing, no method is good.** The judge is the best one, just ahead of the joined rank, but <!-- N:industrial_final/languages/en/methods/judge/AUROC/proof missing|decimal -->0.66<!-- /N --> is closer to guessing (0.5) than to
  perfect (1).
- **On new documents the confidence is too high.** For its answers about the manuals the judge promises <!-- N:details/confidence of the given answers/industrial/en/promised -->60<!-- /N --> % on average, but <!-- N:details/confidence of the given answers/industrial/en/right -->46<!-- /N --> % are right.
  For German questions it promises <!-- N:details/confidence of the given answers/industrial/de_en/promised -->57<!-- /N --> % and <!-- N:details/confidence of the given answers/industrial/de_en/right -->44<!-- /N --> % are right. On the EU reports the two fit (<!-- N:details/confidence of the given answers/hr/en/promised -->54<!-- /N --> and <!-- N:details/confidence of the given answers/hr/en/right -->55<!-- /N --> %). They fit there because
  the confidence was adjusted with these questions. So read the confidence in the demo as a score, not as a probability.

### Finding the page

NDCG@10 says how good the order of the first ten pages is: 100 is perfect, and a marked page at the top counts more.

<!-- TABLE:search -->
| NDCG@10 x 100 | aircraft manuals (final test): English | aircraft manuals (final test): German as it is | aircraft manuals (final test): German, translated | EU reports (tuning): English | EU reports (tuning): German as it is | EU reports (tuning): German, translated |
| --- | :-: | :-: | :-: | :-: | :-: | :-: |
| words only (BM25) | 46 | 13 | 38 | 49 | 6 | 44 |
| one vector per passage (e5-small) | 40 | 17 | 33 | 49 | 33 | 46 |
| one vector per word piece (ColBERT) | 52 | 14 | 45 | 55 | 12 | 51 |
| **the three text methods together** | 50 | 21 | 43 | 57 | 21 | 53 |
| picture of the page only (1,024 pixels) | 41 | 4 | 34 | 46 | 6 | 40 |
| **text and picture together** (1,024 pixels) | 51 | 20 | 43 | 57 | 17 | 53 |
<!-- END -->

- **A German question breaks the word search, and a small translation model repairs most of it.** With the three text methods together, translated questions reach <!-- N:industrial_retrieval/systems/text (3 methods)/de_en/ndcg10 -->43<!-- /N --> on the manuals, English ones <!-- N:industrial_retrieval/systems/text (3 methods)/en/ndcg10 -->50<!-- /N -->, a difference of <!-- N:industrial_retrieval/differences/text (3 methods) (de_en) minus text (3 methods) (en)|points -->-7.7 (-10.1 to -5.4)<!-- /N -->. On the EU reports the
  loss is smaller: <!-- N:hr_retrieval/differences/text (3 methods) (de_en) minus text (3 methods) (en)|points -->-4.0 (-5.7 to -2.2)<!-- /N -->. Even e5-small, which reads German itself, gets better with the
  translation: <!-- N:industrial_retrieval/differences/e5-small (de_en) minus e5-small (de)|points -->+15.4 (+12.2 to +18.9)<!-- /N --> on the manuals.
- **Joining three methods helped on the EU reports, but not on the manuals.** Against ColBERT alone it brought <!-- N:hr_retrieval/differences/text (3 methods) (en) minus ColBERT (en)|points -->+2.2 (+0.3 to +4.1)<!-- /N --> there and <!-- N:industrial_retrieval/differences/text (3 methods) (en) minus ColBERT (en)|points -->-1.2 (-3.0 to +0.6)<!-- /N --> here.
- The share of marked pages among the first five and ten and the values for each kind of evidence are in `results/*_retrieval.json`.
- **Is my measuring right?** I repeated three published values for the English EU questions, with the page text of the data set:
  BM25 <!-- N:hr_retrieval/systems/BM25, given text/en/ndcg10|one -->49.6<!-- /N --> (published 49.6), ColBERT <!-- N:hr_retrieval/systems/ColBERT, given text, 512 word pieces/en/ndcg10|one -->53.1<!-- /N --> (52.7), and the image model with 2,048 pixels <!-- N:hr_retrieval/systems/page image, 2048 pixels/en/ndcg10|one -->49.3<!-- /N --> (47.0). The first
  two fit. The third is 2.3 points higher than published; I do not know why.

### What does the picture of the page add?

<!-- TABLE:pages -->
| English questions: labelled pages among the best 10, % | aircraft manuals (final test): evidence in the text | aircraft manuals (final test): evidence only in tables or pictures | EU reports (tuning): evidence in the text | EU reports (tuning): evidence only in tables or pictures |
| --- | :-: | :-: | :-: | :-: |
| words only (BM25) | 51 (46 to 56) | 28 (19 to 38) | 56 (52 to 60) | 36 (23 to 49) |
| one vector per passage (e5-small) | 47 (42 to 52) | 20 (12 to 29) | 54 (50 to 58) | 33 (20 to 46) |
| one vector per word piece (ColBERT) | 54 (49 to 58) | 29 (20 to 40) | 62 (58 to 66) | 43 (30 to 56) |
| **the three text methods together** | 56 (51 to 61) | 29 (19 to 38) | 64 (60 to 68) | 41 (28 to 54) |
| picture of the page only (1,024 pixels) | 43 (38 to 48) | 28 (19 to 37) | 50 (46 to 55) | 40 (27 to 52) |
| **text and picture together** (1,024 pixels) | 55 (51 to 60) | 29 (19 to 38) | 62 (58 to 66) | 43 (30 to 57) |
<!-- END -->

- **On the manuals the picture did not help to find pages.** Added to the text methods it changes the share of marked pages that are
  found by <!-- N:industrial_retrieval/differences/pages found with the page image minus without, evidence in the text|points -->-0.7 (-2.6 to +0.9)<!-- /N --> points if the evidence stands in the text, and by <!-- N:industrial_retrieval/differences/pages found with the page image minus without, evidence only in tables or pictures|points -->+0.2 (-5.0 to +5.3)<!-- /N --> if it is only in tables or
  pictures. On the EU reports the second value is <!-- N:hr_retrieval/differences/pages found with the page image minus without, evidence only in tables or pictures|points -->+1.8 (+0.0 to +5.6)<!-- /N -->.
- **Alone it finds fewer pages than a plain word search,** but as many if the evidence is only in tables or pictures. With larger pictures it may be
  better there: on the EU reports the image model finds <!-- N:hr_retrieval/labelled pages in the best 10/page image, 2048 pixels/evidence only in tables or pictures|interval -->50 (37 to 63)<!-- /N --> % of these pages with 2,048 pixels, the word search <!-- N:hr_retrieval/labelled pages in the best 10/BM25/evidence only in tables or pictures|interval -->36 (23 to 49)<!-- /N --> %.
  These are only 54 questions. Added to the three text methods, the larger pictures found no more of these pages.

The same question for the whole system, where the picture also helps to mark the place and to judge:

<!-- TABLE:picture -->
| right places, of 100 questions | text (final system) | text and pictures | difference |
| --- | :-: | :-: | :-: |
| aircraft manuals (final test), English | 32 (26 to 37) | 34 (29 to 40) | +2.1 (-0.7 to +5.0) |
| aircraft manuals (final test), German | 24 (19 to 29) | 24 (19 to 29) | +0.0 (-2.8 to +3.2) |
| aircraft manuals (final test), both | 28 (23 to 33) | 29 (24 to 34) | +1.1 (-1.2 to +3.5) |
| EU reports (tuning), English | 37 (32 to 42) | 37 (32 to 43) | +0.3 (-3.1 to +4.1) |
| EU reports (tuning), German | 29 (24 to 34) | 32 (27 to 37) | +3.1 (-0.3 to +6.6) |
| EU reports (tuning), both | 33 (28 to 38) | 35 (30 to 39) | +1.7 (-1.1 to +4.9) |
<!-- END -->

- **In the end it brings little or nothing.** All these differences can be chance.
- **The final system uses only the text, because of a rule that I wrote down before I had the numbers.** The picture may only help to
  search if reading the pages with 1,024 pixels instead of 2,048 costs the image model at most 2 points (NDCG@10 x 100, EU reports);
  2,048 pixels are too slow on my laptop for all manuals. It cost <!-- N:hr_compare/decisions/1 page size/loss with 1,024 pixels|one -->3.5<!-- /N --> (<!-- N:hr_compare/decisions/1 page size/loss with 1,024 pixels|range -->1 to 6<!-- /N -->). With larger pictures the result on the manuals could be different;
  I did not test that. The rule for the whole system was met: at least 1 more right place of 100 on the EU reports, it was <!-- N:hr_compare/decisions/2 system/gain by the picture|one -->1.7<!-- /N -->. It did not count, because
  this first rule had already excluded the picture. My first plan also allowed to use the picture only to sort the pages again that the text methods
  had found; I did not try this. All four rules of this kind stand at the top of [`experiments/compare.py`](experiments/compare.py).

### Marking the place

<!-- TABLE:boxes -->
| English questions: area F1 on a page that is known to be right | aircraft manuals (final test) | EU reports (tuning) |
| --- | :-: | :-: |
| the whole page | 0.30 (0.28 to 0.32) | 0.30 (0.28 to 0.32) |
| all text and figures of the page | 0.41 (0.38 to 0.43) | 0.42 (0.40 to 0.44) |
| best paragraph by words (BM25) | 0.34 (0.31 to 0.37) | 0.39 (0.36 to 0.42) |
| best paragraph by ColBERT | 0.40 (0.37 to 0.43) | 0.46 (0.43 to 0.49) |
| best paragraph by the heat map of the picture | 0.29 (0.26 to 0.32) | 0.35 (0.33 to 0.38) |
| my marker without the question (layout only) | 0.39 (0.36 to 0.41) | 0.44 (0.42 to 0.46) |
| **my marker** | 0.51 (0.48 to 0.53) | 0.56 (0.53 to 0.58) |
| my marker, only pages with two people, against one person at a time | 0.49 (0.45 to 0.52) | 0.56 (0.51 to 0.60) |
| one person against another, the same pages | 0.65 (0.61 to 0.69), 570 pages | 0.62 (0.58 to 0.67), 281 pages |
<!-- END -->

This is only a part of the task: here the right page is given. Only the English questions were measured. The last two rows belong together: on the
same pages, my marker and a second person are both compared with one person at a time. 76 of the 570 pages of the manuals were marked by three people:
there only the first two in the data are compared with each other, and my marker with all three.

- **My marker is clearly better than the simple methods and clearly worse than a person.** The question matters: without it the same
  marker loses <!-- N:industrial_final_boxes/gain from the question|plain -->0.12 (0.10 to 0.14)<!-- /N --> on the manuals.
- **It helps with text, not with tables and pictures.** On pages of the manuals whose proof is only text it reaches <!-- N:industrial_final_boxes/methods/trained scorer/f1 by kind/text only|decimal -->0.50<!-- /N -->, and marking all text and figures of the page <!-- N:industrial_final_boxes/methods/all text and figures/f1 by kind/text only|decimal -->0.37<!-- /N -->. On pages with a table as proof it is <!-- N:industrial_final_boxes/methods/trained scorer/f1 by kind/table|decimal -->0.54<!-- /N --> and <!-- N:industrial_final_boxes/methods/all text and figures/f1 by kind/table|decimal -->0.54<!-- /N -->, with a picture <!-- N:industrial_final_boxes/methods/trained scorer/f1 by kind/picture|decimal -->0.65<!-- /N --> and <!-- N:industrial_final_boxes/methods/all text and figures/f1 by kind/picture|decimal -->0.64<!-- /N -->: there my marker is not better than marking everything.

### Short answers

<!-- TABLE:answers -->
|  | aircraft manuals (final test), English | aircraft manuals (final test), German | EU reports (tuning), English | EU reports (tuning), German |
| --- | :-: | :-: | :-: | :-: |
| questions asked in each of the three cases | 100 | 100 | 40 | 40 |
| replies that got a proven sentence: everything is there | 27 of 68 | 20 of 54 | 11 of 26 | 7 of 22 |
| replies that got a proven sentence: the topic is missing | 5 of 25 | 1 of 13 | 3 of 9 | 2 of 6 |
| replies that got a proven sentence: only the proof is missing | 11 of 51 | 10 of 36 | 5 of 14 | 2 of 10 |
| sentences: source is named, % | 89 (82 to 96) | 90 (82 to 96) | 66 (48 to 84) | 88 (74 to 100) |
| sentences: numbers are in the source, % | 71 (60 to 82) | 69 (56 to 80) | 58 (38 to 76) | 69 (48 to 86) |
| sentences: second network agrees, % | 45 (33 to 56) | 34 (23 to 46) | 42 (24 to 60) | 30 (14 to 50) |
| sentences: source is on a page that people marked, % | 61 (48 to 73) | 63 (51 to 75) | 46 (28 to 64) | 47 (27 to 66) |
| sentences: source is in a box of people, % | 34 (23 to 45) | 42 (29 to 55) | 42 (22 to 60) | 46 (27 to 65) |
| language model, told to refuse, says “not found”: everything is there, % | 79 (71 to 87) | 58 (48 to 68) | 72 (57 to 85) | 48 (32 to 62) |
| language model, told to refuse, says “not found”: topic missing, % | 95 (90 to 99) | 71 (62 to 80) | 92 (82 to 100) | 57 (42 to 72) |
| language model, told to refuse, says “not found”: only the proof is missing, % | 93 (88 to 97) | 73 (64 to 82) | 80 (68 to 90) | 52 (38 to 68) |
| language model, told to refuse, says “not found”: it gets the marked places of a right page, % | 91 (85 to 96) | 50 (40 to 60) | 80 (68 to 92) | 48 (32 to 62) |
| my judge, the same questions: everything is there, % | 32 (23 to 41) | 46 (36 to 56) | 35 (20 to 50) | 45 (30 to 60) |
| my judge, the same questions: topic missing, % | 75 (66 to 84) | 87 (80 to 93) | 78 (65 to 90) | 85 (72 to 95) |
| my judge, the same questions: only the proof is missing, % | 49 (39 to 59) | 64 (55 to 73) | 65 (50 to 80) | 75 (62 to 88) |
<!-- END -->

The missed relative also touches the rows "topic missing" of the manuals: it stayed visible for <!-- N:details/a relative stayed visible/of the questions with short answers|of -->35 of 100<!-- /N --> questions here.

How good are the checks themselves? I tested them with the reference answers of the EU reports: each sentence once with all text
that people marked for its question (right source) and once with a place that nobody marked (wrong source). A long source is read in
parts, and the best agreement counts. The right source is longer (<!-- N:hr_support/parts per source, right source|int -->8.1<!-- /N --> parts on average, the wrong one <!-- N:hr_support/parts per source, wrong source|int -->1.6<!-- /N -->) and so has more chances to be
accepted: the two columns are not fully comparable.

<!-- TABLE:checker -->
| 222 sentences of the reference answers, % accepted | right source (should be high) | wrong source (should be low) |
| --- | :-: | :-: |
| the network agrees | 57 (50 to 64) | 6 (2 to 10) |
| all numbers are in the source | 87 (82 to 92) | 49 (41 to 56) |
| both | 53 (46 to 60) | 3 (1 to 5) |
| 30 simple invented pairs: the network agrees | 6 of 10 | 1 of 20 |
<!-- END -->

- **Often there is no short answer, only the marked text.** Of <!-- N:industrial_answers_en_always/checks/complete/questions|int -->68<!-- /N --> English replies about the manuals <!-- N:industrial_answers_en_always/questions with a proven sentence/complete -->27<!-- /N --> kept a sentence that passed all
  checks, of <!-- N:industrial_answers_de_en_always/checks/complete/questions|int -->54<!-- /N --> German ones <!-- N:industrial_answers_de_en_always/questions with a proven sentence/complete -->20<!-- /N -->. The others show the page, the box and the text in it. The rows "sentences" in the first table count
  everything the model wrote, before the checks remove something.
- **A checked sentence does not prove that the place is right.** On the EU reports replies to questions without proof got such a sentence nearly as
  often as other replies (there were only a few). On the manuals they got it less often, but still in <!-- N:details/proven sentences and replies/industrial/en/proof missing|of -->11 of 51<!-- /N --> English replies when only the proof was hidden. The sentence agrees
  with the marked text, but people did not mark this text as the proof.
- **A checked sentence can also be wrong at a right place.** One of the 20 examples shows it ("F-14 vs AV-8 …"): the sentence says that both aircraft must shut
  down the engine while they are refuelled, and the marked text says this about the F-14, but not about the AV-8. All checks passed.
- **The checks are strict, and partly wrong.** With the right source in front of it, the second network rejects <!-- N:hr_support/support model agrees, right source|rest -->43 (36 to 50)<!-- /N --> %
  of the sentences. With a wrong source all checks together let <!-- N:hr_support/both checks, wrong source|interval -->3 (1 to 5)<!-- /N --> % pass. The network also failed a simple test: 30 short invented
  pairs, of which it had to accept at least 9 of the 10 that follow and at most 2 of the 20 that do not. It accepted <!-- N:hr_support/simple pairs/follow, accepted|int -->6<!-- /N --> and <!-- N:hr_support/simple pairs/do not follow, accepted|int -->1<!-- /N -->.
  I wrote this mark down before the full network ran for the first time, but after a first run with a smaller 8-bit version of it and a try with ten of
  these pairs. In that first run long sources were cut off as well, and only <!-- N:checker_first_run/support model agrees, right source|interval -->9 (4 to 13)<!-- /N --> % of the sentences with the right source were accepted. I
  changed both, so I can not say how much each change brought. All other numbers here are from the full network.
- **The small language model is no good judge.** Told that it may refuse, it said "not found" to <!-- N:industrial_answers_en/the model says not found/right page -->91<!-- /N --> of 100 English questions although it got the
  marked places of a right page, and to <!-- N:industrial_answers_en/the model says not found/topic missing -->95<!-- /N --> with the topic missing. In German it reacts a little more: <!-- N:industrial_answers_de_en/the model says not found/right page -->50<!-- /N --> and <!-- N:industrial_answers_de_en/the model says not found/topic missing -->71<!-- /N -->. So the judge decides, and the model
  has to answer.
- **Showing short answers at all was a close decision.** My rule was: at least 40 % of the English replies about the EU reports keep a checked
  sentence, and at most 20 % of the sentences with a wrong source pass. It was <!-- N:hr_compare/decisions/4 short answers/with a proven sentence|int -->11<!-- /N --> of <!-- N:hr_compare/decisions/4 short answers/replies|int -->26<!-- /N -->; with one less they would be switched off. On the
  manuals the English share is just below this mark, and the German one a little lower.

<!-- TABLE:review -->
**Still open:** nobody has read the answers yet. The automatic checks above are only as good as the programs behind them. `python -m experiments.review build` makes a page with 40 answers and 40 remaining pages for a person; `count` and then `python -m experiments.report` write the agreement here.
<!-- END -->

### Time and memory

<!-- TABLE:speed -->
| seconds: half of the questions are faster (95 of 100 are faster) | aircraft manuals, 5,244 pages, without short answers | EU reports, 1,110 pages |
| --- | :-: | :-: |
| read an English question | 0.05 (0.09) | 0.06 (0.08) |
| translate and read a German question | 0.75 (1.41) | 1.00 (1.22) |
| search all pages | 1.33 (1.56) | 0.35 (0.49) |
| mark the place and judge | 0.05 (0.07) | 0.06 (0.07) |
| **until the page is there** | 1.76 (2.80) | 0.73 (1.61) |
| write a short answer and check it | - | 4.26 (7.68) |
| memory that the programs asked for, GB | 2.5 | 4.1 |
<!-- END -->

Measured on my laptop (4 cores, 8 GB of memory, no use of the graphics unit) with 40 questions, half of them German. Other programs used <!-- N:speed/industrial/load of other programs, %/during|seconds -->9.1<!-- /N --> and <!-- N:speed/hr/load of other programs, %/during|seconds -->7.0<!-- /N --> % of the processor in this time.

- **The page is there after <!-- N:speed/hr/steps/page and marks, together/median|seconds -->0.7<!-- /N --> seconds on the EU reports and <!-- N:speed/industrial/steps/page and marks, together/median|seconds -->1.8<!-- /N --> on the manuals** (middle question). The search takes most of the time on the manuals and grows with the number of pages. A German
  question needs 0.7 to 1.3 seconds more, for the translation.
- **The short answer is the slowest part:** <!-- N:speed/hr/steps/write and check/median|seconds -->4.3<!-- /N --> seconds for the middle question (<!-- N:speed/hr/steps/write and check/count|int -->23<!-- /N --> of the 40 questions got a page and so this step).
- **8 GB of memory are tight.** With the manuals, all models and an open browser less than 0.2 GB stayed free, and my start script
  stopped the measurement twice. So the first column is without the language model. The live page did run with everything on the same laptop: about 7 seconds for a reply with a
  short answer, in a few single tries. `--no-answers` starts it without the language model.

## How it works

```mermaid
flowchart LR
    Q["Question<br>English or German"] --> T["German is translated<br>to English"]
    T --> S["Search: words,<br>passages, word pieces"]
    S --> C["Ten best pages"]
    C --> B["Mark the place<br>on each page"]
    B --> J{"Judge: is the<br>proof there?"}
    J -- "below the limit" --> N["Not found"]
    J -- "above the limit" --> A["Page with a box,<br>short answer"]
    A --> K["Check every sentence:<br>source, numbers, support"]
```

1. **Reading the documents.** The text of a PDF has a position for every letter. My code joins letters to lines, lines to
   paragraphs, finds table rows, headings and pictures, and keeps the rectangle of each one.
2. **Finding the page.** Three methods give every page a score: BM25 compares words, e5-small compares one vector per
   passage, and ColBERT compares every word piece of the question with every word piece of the page. The result lists are
   joined by rank (reciprocal rank fusion). A fourth method, ColModernVBERT, compares the question with small squares of the
   page picture. It is not part of the final system (see "What does the picture of the page add?"); `--images` switches it on.
3. **Marking the place.** Boosted decision trees look at each paragraph, table row and picture and predict which share of it
   people would mark. The program then takes the set with the best expected F1, so there is no threshold to guess.
4. **"Not found".** A logistic regression turns <!-- N:hr_final/signals|int -->23<!-- /N --> signals of each of the ten best pages into a chance that the place is
   right: scores, the distance to the other pages, matching words, how well a single paragraph fits. The limit follows one
   rule that I fixed on the EU reports: if the topic is missing, at most one in five questions may get an answer, English
   and German questions counted together. On the EU reports it is <!-- N:hr_final/both languages together/wrongly answered, topic missing|interval -->20 (16 to 24)<!-- /N --> %, on the aircraft manuals <!-- N:industrial_final/both languages together/wrongly answered, topic missing|interval -->20 (16 to 25)<!-- /N --> %.
5. **Answering.** A small language model (0.8 billion weights) may only read the marked places (the first 900 letters of up to
   four of them; for rows of a table also its title and first row), and it has to answer: the judge before it says "not found" more reliably. A sentence is shown only if it names its source, its numbers are found in this source and
   no known unit speaks against them, and a second small network agrees that the source supports it. Otherwise you see the marked text without an answer.

The repository has its own code for reading the page layout, all search scores, the fusion, the marking, the checks and
the evaluation. Libraries do the standard parts: PDFium reads and draws PDFs, LightGBM grows the trees, scikit-learn fits
the regression, PyTorch, OpenVINO and llama.cpp run the networks.

## Run it yourself

Look at 20 real results first: open [`docs/examples/index.html`](docs/examples/index.html) with a double click (after
downloading the repository). It needs no installation. The program drew them at random, but with a fixed number of each kind
of result, so mistakes are easy to find there; the first table above says how often each kind really happens.

For your own questions you need Python 3.12 or newer, about 5 GB of disk space and 8 GB of memory:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m evidence_rag.download hr models llama
python -m evidence_rag.build hr
python -m evidence_rag.app hr
```

The last three commands download about 2.1 GB, read the 14 reports once (16 minutes on my laptop) and open the page in your browser. If PowerShell
says that running scripts is disabled, enter `Set-ExecutionPolicy -Scope Process RemoteSigned` first; it only counts for this window. On Linux the second
line is `source .venv/bin/activate`, and you have to install llama.cpp yourself.

To search the pictures of the pages as well, download one more model (`python -m evidence_rag.download vision`, 1 GB) and add
`--images` to the last two commands. Reading the pictures takes about two seconds per page on the graphics unit of my laptop.

Your own PDFs: put them into `data/mine/pdfs`, then `python -m evidence_rag.build mine` and
`python -m evidence_rag.app mine`. If you replace a PDF by another one with the same name, delete the folder `data/cache/mine` first. Scanned pages without a text layer are not read. File names must end in `.pdf`
in small letters, and one damaged or locked file stops the reading. The limit for "not found" was set on 14 reports together. With a single
document the judge has little to compare with and says "not found" more often, also when it has the right place: in one short try with a report
of 52 pages it refused two questions about its topic. The button "Show the closest page anyway" still opens the best page.

If a download stops, start the same command again; if a small file stays broken, delete it before. If the program was ended hard, close
`llama-server.exe` in the Task Manager as well.

**All numbers again:** the tables and most numbers on this page come from the files in `results/`. [docs/all_numbers_again.md](docs/all_numbers_again.md) lists the
commands that compute them again, in order. They take many hours on a laptop. `results/frozen.json` holds the state of the code, the models and the data before the final test, and
`python -m experiments.freeze --check` compares it with today. Eight files that only show, count or explain results are not part of this check, and some
of them were written further after the test.

The tests need no models and no documents: `pip install -r requirements-dev.txt`, then `pytest`.

## What this does not show

- **"Topic missing" was not complete on the manuals.** For <!-- N:details/a relative stayed visible/questions|of -->96 of 283<!-- /N --> questions a relative stayed visible (see "How do 100 questions end?"). So the
  numbers for this case are not exact, and the <!-- N:industrial_final/both languages together/wrongly answered, topic missing|one -->20.3<!-- /N --> is probably too high.
- **A wrong place may be right.** People did not label every page. If an unlabelled page also contains the answer, it counts
  as wrong here. The same is true for "only the proof is missing"; how often it happens there, on the EU reports, is part of the open
  check above.
- **The German questions are translations.** A machine translated them from English, so translating them back is easier than
  translating a real question. I tried 40 EU questions in everyday German: <!-- N:hr_everyday/ndcg10/everyday German, translated: three methods -->45<!-- /N --> against <!-- N:hr_everyday/ndcg10/German of the data set, translated: three methods -->52<!-- /N --> (NDCG@10 x 100, difference <!-- N:hr_everyday/everyday minus data set, translated, three methods|points -->-6.7 (-16.9 to +2.8)<!-- /N -->). That is a hint, not a proof, and no person has reviewed the wording yet.
- **Two collections are not the world.** Both have clean PDFs with a text layer. Scanned pages, handwriting and other
  languages are not tested. Tables that are turned by 90 degrees are cut in the wrong direction, and on pages in landscape format the
  text in the margin can join two rows of a table.
- **No comparison with large models.** The paper of the data set reports lower box values for large models, but they had to find
  the right pages themselves and answered in a different format. The numbers must not be compared.
- **The automatic checks do not prove that an answer is right.** They only compare it with the marked text, and the network
  that judges the support makes mistakes: with the right source in front of it, it rejected <!-- N:hr_support/support model agrees, right source|rest -->43 (36 to 50)<!-- /N --> % of the sentences.
- **The number check has gaps.** It reads 3/8 as two numbers and knows only common units. Of the number words it knows only two to twelve and the tens: "fifteen
  minutes" passes this check even if the source says 90. It also accepts a part name that is only the beginning of a longer one (AN6 in AN62).
- **The small language model sometimes invents something.** In a live try it wrote "every 500 flight hours", in English and in German. This number comes
  from the example in its instructions; the marked text said 90 days. The number check removed both sentences. The checks do not catch everything,
  so read the marked text.
- **Use only PDFs that you trust.** Hidden text and instructions inside a PDF are read like normal text.
- **Long questions and long answers are cut.** One of the three search methods reads only about the first 35 words of a question, and the language
  model stops after 110 word pieces, so an answer can end in the middle of a sentence.
- **The language of a question is guessed from small words and umlauts.** A few German key words alone may be taken for English, so write a whole sentence.
- **The questions without an answer are made, not real.** I hid pages. A person who asks about something that was never in the
  manuals may ask differently.
- **The program with its models ran only on Windows so far,** on one laptop. On Linux only the automatic tests ran (Ubuntu 24.04, see the
  badge at the top). The Linux commands above are not tested.
- **The models may know the documents.** All of them are public, and so are the open models. I can not check if they saw them before.

## What I would do next

- **Judge the proof by reading it.** The judge only sees numbers about a page. A small network that reads the question and the marked
  place together could notice that the text is about the topic but does not answer the question. This is the weakest point today.
- **Find out why questions written by a language model fail on the manuals.**
- **Recognise related documents by their first page,** not only by the file name. Then hide the topic again and measure on other manuals.
- **Mark tables and pictures better.** There my marker is not better than marking the whole content of the page.
- **Find a better check for the short answers.** The network I use rejects too many true sentences.
- **Ask people who work with such manuals** for their own questions, in German as well.

## Project layout

```text
evidence_rag/     the assistant: PDF text and layout, search, marking, judge, answers, demo page
  trained/        the box marker and the judge, small text files
experiments/      every measurement, one file each; report.py fills the tables above
results/          the measured numbers (JSON); frozen.json was written before the final test
tests/            fast tests without models or downloads
docs/             pictures, 20 prepared examples and two longer texts
```

## Sources and licences

- The code and the parts that I trained (`evidence_rag/trained`) are under the [MIT licence](LICENSE). The questions, labels, documents and models below
  keep their own licences, also where a part of them is shown in this repository (examples, pictures, animation).
- Questions and labels: ViDoRe v3, parts [HR](https://huggingface.co/datasets/vidore/vidore_v3_hr) and
  [Industrial](https://huggingface.co/datasets/vidore/vidore_v3_industrial), by António Loison, Quentin Macé, Antoine Edy, Victor Xing, Tom Balough,
  Gabriel Moreira, Bo Liu, Manuel Faysse, Céline Hudelot and Gautier Viaud ([paper](https://arxiv.org/abs/2601.08620)), licence
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changed here: the boxes were moved to the visible part of the page, the examples show only
  the boxes of the closest person, and 40 German questions were written again in everyday words (`experiments/everyday_german.json`).
- Documents: they keep the terms of their publishers. The EU reports are © European Union, CC BY 4.0. The manuals are technical orders of the U.S. Air Force,
  some of them joint manuals with the Navy, the Army and the Marine Corps; all are approved for public release, distribution is unlimited.
- Models and programs that `evidence_rag.download` fetches:

  | Download | From | Size | Licence |
  | --- | --- | --: | --- |
  | multilingual-e5-small | [intfloat](https://huggingface.co/intfloat/multilingual-e5-small) | 493 MB | MIT |
  | mxbai-edge-colbert-v0-32m | [mixedbread-ai](https://huggingface.co/mixedbread-ai/mxbai-edge-colbert-v0-32m) | 135 MB | Apache 2.0 |
  | ColModernVBERT ([paper](https://arxiv.org/abs/2510.01149)) | [ModernVBERT, merged version](https://huggingface.co/ModernVBERT/colmodernvbert-merged) | 1,012 MB | MIT |
  | opus-mt-de-en | [Helsinki-NLP](https://huggingface.co/Helsinki-NLP/opus-mt-de-en) | 301 MB | Apache 2.0 |
  | Qwen3.5-0.8B, made small (Q4_K_M) by [unsloth](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF) | original: [Qwen](https://huggingface.co/Qwen/Qwen3.5-0.8B) | 533 MB | Apache 2.0 |
  | mDeBERTa-v3 for language inference | [MoritzLaurer](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) | 574 MB | MIT |
  | llama.cpp, build b13710, for Windows | [ggml-org](https://github.com/ggml-org/llama.cpp/releases/tag/b13710) | 28 MB | MIT |
  | HR: questions, labels and EU reports | see above | 55 MB | CC BY 4.0 |
  | Industrial: questions, labels and manuals | see above | 633 MB | questions and labels CC BY 4.0; manuals approved for public release |

- Ideas: BM25 (Robertson and Zaragoza, 2009), reciprocal rank fusion (Cormack and others, 2009), late interaction (Khattab and
  Zaharia, ColBERT, 2020; Faysse and others, ColPali, 2024), boxes from the similarity of image squares
  ([Patch-to-region relevance propagation](https://arxiv.org/abs/2512.02660), 2025).
