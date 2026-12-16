# Papers and slides

Everything the team handed in for CS 59300, newest first. The final report and
slides are the current description of the project; the older documents are kept
as a record and describe earlier versions.

| Folder | When | Contents |
|---|---|---|
| [`final/`](final/) | December 2026 | Final report ([PDF](final/Factored_Intent_Bottlenecks_for_In_Context_Imitation_Learning.pdf), [LaTeX](final/factored_intent_final.tex), [figures](final/figures/)) and slides ([PDF](final/Factored%20Intent%20Bottlenecks%20for%20In-Context%20Imitation%20Learning%20Final%20Presentation.pptx.pdf)) |
| [`midterm/`](midterm/) | November 2026 | Midterm report sources: [`factored_intent.tex`](midterm/factored_intent.tex), and an earlier draft, [`midterm_report.tex`](midterm/midterm_report.tex) |
| [`abstract/`](abstract/) | October 2026 | Proposal ([PDF](abstract/export/cs593irl_project_abstract.pdf), [Markdown](abstract/export/project_abstract.md), [LaTeX](abstract/ReadingReport_Template.tex)) |

## What changed since the proposal

- A demo recorded on a different table layout no longer counts as "irrelevant",
  and trust no longer has a scene-relevance factor. A demo of the right task is
  valid evidence wherever it was recorded.
- The 4 context demos now come from any layout. In evaluation they come from 4
  different layouts, none of them the one the robot is tested on.
- The cube and zone parts of the latent each read only their own evidence, after
  an earlier encoder misread held-out intents from how the arm moved.
