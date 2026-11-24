# Authoring note for panel_v0

Written on 2026-11-24 by an AI assistant working as a background agent, at the request of the project owner.

## Declaration

I had no information about any manuscript this panel will review: no titles, topics, authors, journals of origin, outcomes, or counts. I was instructed not to ask and did not. Apart from the `panel_v0` folder, which I created and which holds only these files, I did not open, list or search the project directory or any other project directory on this machine. The three concern examples in `reviewer_instructions.md` are invented and describe no real paper.

## How these files were written

The instruction text and schema come from my own knowledge of how editorial review works at management science, operations and information systems journals. The venue profiles combine that knowledge with public web sources, listed with URLs in `venue_profiles/SOURCES.md`.

What I consulted:

- Web searches and page fetches for editors' statements, editorials, annual reports and publisher metrics pages.
- On this machine, only: my own output files; cached copies of six public PDFs that the fetch tool saved when I retrieved them from the web (two EJOR editors' slide decks, two Decision Sciences documents, the Operations Research annual report, and the open-access copy of an ISR editorial); and one scratch text extract of that ISR editorial, since deleted. I also ran the start-up scripts of a browser tool, which then failed to load any publisher page.

INFORMS PubsOnline and Wiley Online Library refused automated access. Facts from those pages were seen only through search-engine summaries and are marked [S] in `SOURCES.md`. Every "what referees are known to be strict about" section is my characterisation of field reputation, not a journal statement.

## Things the operator should know

- **Slots.** `{ROLE}` takes one of `department_editor`, `associate_editor`, `referee_methods`, `referee_domain`. It appears twice. `{VENUE_PROFILE}` takes the full text of one profile file. The instruction text contains no other curly braces, so plain replacement and format-style substitution give the same result (tested for all 28 combinations).
- **The reviewer does not see the schema file.** The instruction text describes every key and allowed value in prose. If the schema changes, the Output section must change with it.
- **Checks the schema cannot express.** Probabilities sum to 1; `decision` is the highest-probability outcome; concern ids are unique; the top three ids exist in `concerns`. These are listed in the schema's `$comment` and need checking in code.
- **Assumptions I made.** The decision being forecast is the first-round decision. A "reject and resubmit" counts as a rejection. Every role, including referees, forecasts the journal's decision and can assign probability to desk rejection.
- **Manuscript preparation.** Strip markers of a manuscript's fate before use (journal headers, received and accepted dates, DOIs, "forthcoming" notes). The instructions tell the reviewer to disregard them, but removal is safer. Supply appendices where they exist.

## Verification performed

The schema was checked with a small hand-written checker covering the keywords it uses (no standard JSON Schema validator was installed): one valid sample passed and 17 deliberately invalid samples were rejected. Profile lengths are 437 to 447 words. The instruction text is 4,136 words.

## Not done

These files have not been independently reviewed, and the instructions have not been run against any manuscript.
