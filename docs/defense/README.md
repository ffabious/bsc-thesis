# Thesis defense

The [editable slides](defense-en.pptx) include English speaker notes with a suggested pace and sources. The [PDF](defense-en.pdf) contains the same slides without the notes. Both versions use a 16:9 canvas.

## Ten-minute talk

The main talk ends on slide 12. Allow about 9 minutes 50 seconds for the 1,090-word script at roughly 111 words per minute. The timestamps are rehearsal targets.

| Time | Slides | Purpose |
| --- | ---: | --- |
| 0:00–1:15 | 1–2 | Introduce the research question and distinguish a fixed delay from an on-request refresh. |
| 1:15–2:10 | 3 | Define the prediction task, the disjoint groups and the two ranking metrics. |
| 2:10–3:50 | 4–5 | Explain what two recent plays recover and why caching the list changes serving cost. |
| 3:50–5:30 | 6–7 | Show how the controller uses the stored ranking and compare it with a fixed refresh rule. |
| 5:30–7:25 | 8–9 | Introduce personal transitions. Separate the effect of memory from the effect of fewer updates. |
| 7:25–9:00 | 10–11 | Compare average and slow requests, then explain which tracks gained or lost top-100 hits. |
| 9:00–9:50 | 12 | State the limitations and the next test. |

## Discussion

Use slides 13–15 only when relevant to a question. They cover [equal refresh quotas](../../reports/experiments/matched-refresh-blocks.md), [reuse of attention states](../../reports/experiments/aligned-kv.md) and [conditional use of a neural ranker](../../reports/experiments/selective-ranking.md). All three results concern development data.

The [evidence index](../../reports/experiments/maintenance-studies.md) links to the independent listener studies behind the main talk. The [university guidelines](../guidelines/thesis-guidelines.pdf) describe the presentation requirements in Section 4.2.
