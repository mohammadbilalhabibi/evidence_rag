# Why do questions written by a language model fail on the manuals?

People wrote about half of the questions of the data set, a language model wrote the others. On the aircraft manuals the program finds the
right place for many more questions of people. This page looks for the reason. It belongs to the [README](../README.md), which also explains
the words used here.

This analysis was made only after the final test. Nothing was changed because of it, and the numbers in the README stay as they are.

<!-- TABLE:authors -->
| English questions, % | aircraft manuals (final test): written by people | aircraft manuals (final test): written by a language model | EU reports (tuning): written by people | EU reports (tuning): written by a language model |
| --- | :-: | :-: | :-: | :-: |
| number of questions | 177 | 106 | 167 | 151 |
| the first page is in a right document | 77 (70 to 83) | 69 (60 to 77) | 83 (77 to 88) | 85 (79 to 90) |
| the first page is a page that people marked | 67 (60 to 74) | 25 (18 to 33) | 59 (52 to 66) | 60 (52 to 68) |
| if so: the box is right | 71 (62 to 78) | 78 (63 to 93) | 80 (72 to 88) | 78 (69 to 86) |
| **right place** | 42 (35 to 50) | 14 (8 to 21) | 40 (32 to 47) | 34 (27 to 42) |
| wrong place | 36 (29 to 43) | 41 (31 to 50) | 28 (22 to 35) | 32 (25 to 40) |
| “not found” | 21 (16 to 28) | 45 (36 to 55) | 32 (25 to 40) | 33 (26 to 41) |
| right place, % of the given answers | 54 (45 to 63) | 26 (16 to 38) | 58 (50 to 67) | 51 (42 to 61) |
<!-- END -->

## What the numbers show

- **They are lost while the program looks for the page.** The box is as good as for the other questions. It is not one weak part of my
  program either: each search method alone finds a marked page first far less often, BM25 for <!-- N:details/by author/industrial/first page labelled, one method alone/BM25/people -->59<!-- /N --> and <!-- N:details/by author/industrial/first page labelled, one method alone/BM25/a language model -->18<!-- /N --> % of the questions, ColBERT for
  <!-- N:details/by author/industrial/first page labelled, one method alone/ColBERT/people -->67<!-- /N --> and <!-- N:details/by author/industrial/first page labelled, one method alone/ColBERT/a language model -->32<!-- /N --> %, the page image for <!-- N:details/by author/industrial/first page labelled, one method alone/page image/people -->51<!-- /N --> and <!-- N:details/by author/industrial/first page labelled, one method alone/page image/a language model -->24<!-- /N --> %.
- **Many of them are too broad.** The makers of the data set gave the language model only summaries of one or several sections; people saw
  such summaries or the pages. One of its questions is "Explain the role of environmental compliance measures in hazardous operational
  environments, referencing specific implementation strategies from aircraft maintenance protocols." Many pages could answer it, but only 3
  are marked. To count such questions, another language model sorted all of them twice, without knowing the author or the result. On the
  manuals, <!-- N:details/by author/industrial/how definite: right places and questions/broad/a language model/1|int -->41<!-- /N --> of the <!-- N:details/by author/industrial/steps/en/a language model/questions|int -->106<!-- /N --> questions by the language model are broad or do not tell where to look, and <!-- N:details/by author/industrial/how definite: right places and questions/broad/people/1|int -->8<!-- /N --> of the <!-- N:details/by author/industrial/steps/en/people/questions|int -->177<!-- /N --> by people. Only <!-- N:details/by author/industrial/how definite: right places and questions/broad/a language model/0|int -->1<!-- /N --> of
  these <!-- N:details/by author/industrial/how definite: right places and questions/broad/a language model/1|int -->41<!-- /N --> ended at the right place.
- **They use other words than the manual.** On the best marked page stand <!-- N:details/by author/industrial/share of the question words on the best labelled page/people -->64<!-- /N --> % of the words in a question by people and <!-- N:details/by author/industrial/share of the question words on the best labelled page/a language model -->44<!-- /N --> % in one by the language
  model (the middle question; rare words count more).
- **This explains about half of the difference.** It is <!-- N:details/by author/industrial/right places, people minus language model/as measured|points -->+28.2 (+18.2 to +38.0)<!-- /N --> right places of 100. With the same mix of definite and broad questions and
  of words it would still be <!-- N:details/by author/industrial/right places, people minus language model/same mix, also of the words|points -->+13.6 (+4.0 to +23.0)<!-- /N -->. Definite questions by the language model also fail more often: <!-- N:details/by author/industrial/how definite: right places and questions/definite/a language model|of -->12 of 54<!-- /N --> at the right place, against
  <!-- N:details/by author/industrial/how definite: right places and questions/definite/people|of -->72 of 164<!-- /N -->. I do not know the reason for the rest.
- **The kind of evidence is not the reason.** With evidence only in the text it is <!-- N:details/by author/industrial/right places and questions/text only/people|of -->39 of 96<!-- /N --> against <!-- N:details/by author/industrial/right places and questions/text only/a language model|of -->8 of 61<!-- /N -->, with tables <!-- N:details/by author/industrial/right places and questions/table/people|of -->25 of 57<!-- /N --> against <!-- N:details/by author/industrial/right places and questions/table/a language model|of -->5 of 31<!-- /N -->,
  with only one marked page <!-- N:details/by author/industrial/right places and questions/one labelled page/people|of -->26 of 57<!-- /N --> against <!-- N:details/by author/industrial/right places and questions/one labelled page/a language model|of -->3 of 23<!-- /N -->.
- **On the EU reports no clear difference can be seen:** <!-- N:details/by author/hr/right places, people minus language model/as measured|points -->+5.1 (-5.1 to +15.6)<!-- /N --> right places of 100. There, fewer of the language model's questions are broad (<!-- N:details/by author/hr/how definite: right places and questions/broad/a language model/1|int -->30<!-- /N --> of <!-- N:details/by author/hr/steps/en/a language model/questions|int -->151<!-- /N -->), and their words fit the pages almost as well.

## How sure is the sorting?

The language model that sorted all questions and read 32 of them is a larger one outside of this project; its name is not given here. It is not
the small model that writes the short answers. No person has checked its work.

The two passes agree for <!-- N:details/by author/industrial/both passes say definite or both say broad -->95<!-- /N --> % of the questions about the manuals on whether a question is definite or broad. 16 questions
(<!-- N:details/by author/industrial/how definite: right places and questions/between/people/1|int -->5<!-- /N --> by people, <!-- N:details/by author/industrial/how definite: right places and questions/between/a language model/1|int -->11<!-- /N --> by the language model) lie in between and are in neither count above. In the calculation with the same mix they count as broad.

## The labels have gaps, for both groups

A language model read 32 failed questions twice. In both readings another page without a label answers
the question as well in <!-- N:failed_questions/a language model/a page without a label answers it as well|int -->11<!-- /N --> of <!-- N:failed_questions/a language model/read|int -->20<!-- /N --> questions by the language model and in <!-- N:failed_questions/people/a page without a label answers it as well|int -->5<!-- /N --> of <!-- N:failed_questions/people/read|int -->12<!-- /N --> by people. One paragraph, for example, stands in 19 manuals and
is marked in one. In <!-- N:failed_questions/people/right page, but the mark is too large or beside it|int -->6<!-- /N --> of the <!-- N:failed_questions/people/read|int -->12<!-- /N --> failed questions by people the page was right and only the mark did not fit. If I count exactly the same text on
another page as right, the main number of the final test changes from <!-- N:same_text/industrial/right place as measured|one -->31.8<!-- /N --> to <!-- N:same_text/industrial/right place if the same text counts|one -->32.5<!-- /N -->. I left the labels as they are. These readings
showed no shift between the boxes of people and the pages. No person has checked them yet.
